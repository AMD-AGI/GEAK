#!/usr/bin/env python3
"""The L4 deliverable of a layer task: the KF handback directory (design v3 §7, docs/handback.md).

  handback.py pack  --task T --eval-dir E --accept A --out O [--contract C]
  handback.py check --handback O --task T [--gpu [--work W] [--fallback-tol X]]

``O`` (``<eval_dir>/deliverables/<short_name>/handback``) has the KF template's files
(``knowledge/handback_template/``, KF MonoKernel UT interface spec §4) plus our manifest:

  kernel_src/       the installed kernel_src/ of T (incl. the adapter of meta.candidate_bind, mk_adapter.py)
  support.json      the KF keys: phases, widths, max_context, tp, ep, required_gpu_count, dtypes, layers, refusals;
                    required_gpu_count = world_size(meta) (the process count of the frozen run, = meta.tp; below)
                    is next to tp because KF's multi-GPU check reads it there; then our V3 extension
                    keys: framework (Freeze's meta.framework stamp) and kv_layout (kernel_src/mk_kv_layout.json + the
                    mk_guard.json tensor specs as runtime_check), both enforced at run time by mk_runtime.guard
  init.py           prepare(ctx): mk_runtime.guard.prepare (framework check, logged), then import only (imports the
                    fused kernel module, calls its prepare(ctx) only if the module defines one; no warm-up kernel
                    launch yet)
  ut_result.json    the accepting gate's verdict on exactly this kernel_src, with its sha256 and the top-level
                    required_gpu_count of support.json
  notes.md          the template's headings, filled from the contract / gate / refusals
  handback.json     sha256 of every file, the source of each, the full refusal records, the freeze and deployment
                    regimes (``regimes_of``: the land / serving A/B runs the deployment regime)

pack sources (§7.2):
  * kernel_src: the state the accept report installed. ``A`` is the ``fuse_gate.py walkback --out`` dir: its
    ``walkback.json`` ``installed`` record (``install.json`` of the winner). When walkback installed nothing
    (the walk reached the seed, or nothing passed), the fused seed stays installed: the ``fuse_gate install``
    record of it is used instead, searched in ``dirname(A)/install.json`` (``A`` a gate.json) or ``A/install.json``,
    ``A/wb*/install.json`` (``A`` a dir), then ``<eval_dir>/fuse/*/install.json``, ``<eval_dir>/direct/*/install.json``. Either way
    T/kernel_src must still hash (``fuse_gate.tree_sha``) to the recorded kernel_src_sha and the record's gate
    must be a passing full check of that same sha. K2: then, in the copy only, the legacy kernel_src locators of an
    old install (MK_TASK_DIR-or-../kernel_src forms, AST-matched) become the canonical one (fuse_gate.KS_LOCATE);
    when a file changed, ut_result.json and handback.json record gated_kernel_src_sha256 (the gated sha),
    kernel_src_sha256 (the delivered one) and delivery_rewrite {rule, files {rel: {before_sha256, after_sha256,
    original}}}; any other module-level sys.path change is a warning;
  * support.json: the freeze params of T (meta widths / context_buckets / tp / layer_indices / loaded formats,
    facts/kv.json, ut_manifest regimes) narrowed by the contract (stages.json ``widths`` / ``max_context``),
    refusals = the freeze-derived ones (other width / tp / context / phase / EP / framework build) + ``C/refusals.json``
    (written by the Contract, checked by ``contract_stage.py finish``) + the LHBNC refusal (below);
  * ut_result.json: the gate's result (phase, l1 correctness / speedup vs native, launches) + the task's own
    run/ut_result.json pins + ``kernel_src_sha256`` + ``required_gpu_count``.

GPU count: ``required_gpu_count`` = ``world_size(meta)`` = the process count of the frozen layer task = ``meta.tp``,
since a layer task runs one TP group with dp = ep = 1 (``ep: [1]``; ep > 1 is a freeze refusal). If EP / DP is ever
supported, it is the world size tp x dp (vLLM / SGLang EP reuses the TP x DP ranks), never tp x ep. GEAK itself reads
the count from the frozen task (run/requested_kernel.json, run/RETURN.json, meta.capabilities.multi_rank, all = tp);
``detect_gpu_requirement.py --declaration <handback>`` reads support.json's.

check (CPU):
  * every file present; support.json has exactly the template's keys + the V3 extension keys (framework,
    kv_layout) with the right types (required_gpu_count an int >= 1, not bool, with tp == [required_gpu_count]
    and ep == [1]); handback.json's sha256 of every file holds;
  * the adapter (meta.candidate_bind.file) defines class ``impl_attr`` whose parent is ``target``'s class,
    imported from ``target``'s module;
  * ut_result.json passed and records the sha256 of the handback's kernel_src (``fuse_gate.tree_sha``); the gate
    file it names is re-read: a passing full check (not quick / static_only) of that same sha (warning if gone);
    with delivery_rewrite (K2) the delivered tree is reverted from the recorded spans (each file to before_sha256,
    the tree to gated_kernel_src_sha256, re-applying the rule gives the delivered bytes) and the gate must have
    checked the gated sha;
  * K2: every module-level sys.path change in kernel_src/ is the canonical locator (or a plain own-dir one); the
    flat import (``flat_import``: a flat copy in a dir not named kernel_src, no MK_TASK_DIR, cwd elsewhere,
    PYTHONSAFEPATH=1, the adapter loaded by path, missing frameworks / torch / flydsl stubbed) finds every _KS =
    that dir and no local module outside it; a module that cannot import here is a warning (deferred to --gpu);
  * support.json equals what the freeze params + refusals give (every contract refusal listed), framework = meta.framework,
    kv_layout = the handback's kernel_src/mk_kv_layout.json + mk_guard.json tensors; required_gpu_count also equals
    T/run/requested_kernel.json's (when T has one) and ut_result.json's top-level required_gpu_count;
  * W1 desc kernels (kernel_src/mk_guard.json ``desc``, docs/desc.md): support.json ``framework`` is the vendored
    desc shim's range, a LIST ``[{name, versions, src_commits, shim}]`` (the schema accepts a list for them only, a
    dict otherwise); the freeze refusal is ``<name> other than <versions>``; init.py's prepare picks the shim whose
    ``matches(<installed version>)`` holds, else logs that refusal (the guard refuses the same at admit);
  * V3 guard: kernel_src/mk_guard.json's framework is support.json's and mk_runtime/guard.py is there (problems); the
    adapter not calling mk_runtime.guard.admit or no mk_guard.json (an older kernel) are warnings;
  * §7.3 #2: a layer with a KV cache on an attention backend whose server KV layout is LHBNC (K/V outermost;
    vLLM ROCM_ATTN, e.g. Qwen3) FAILS: the contract-derived kv_strides are block-outermost, the kernel would
    read the wrong KV inside the server. The refusal is listed in ``refusals_added`` (pack also writes it into
    support.json). A recorded layout (``meta.regime.kv_cache_layout`` / ``meta.kv_layout`` /
    ``facts/kv.json`` ``caches[].kv_layout``) wins over the backend rule. When neither a layout nor the backend
    can be determined, the check only WARNS (vLLM KV layer) and does not fail.
check --gpu (run on the TP group's GPUs, under the task's GPU lock, ``stage_scaffold._lock_cmd``):
  * fallback: a copy of T with the handback's kernel_src and a case just outside support.json (a width it does
    not list, at the smallest and the largest supported context bucket) runs the task's ``unittest.py --correctness`` at ``--fallback-tol`` (default 1e-12, i.e. the
    candidate's outputs equal native's; KV writes keep the harness's at-most-one-code rule, §7.3 #5): the
    harness's comparison at that tol, not a byte compare;
  * boundary: a copy with the extreme supported widths x contexts runs ``fuse_gate.py check --phase optimize
    --quick`` (hollow + census): the MonoKernel runs there (1 launch per layer, none of native's kernels).
  * flat import (K2): the CPU flat import again in this env, nothing stubbed: every module must import.
  Copies live under ``--work`` (default ``<handback>/../handback_gpu``); the frozen task is never written.

Both print one JSON line and exit 0 on ok, 1 otherwise; check's JSON has ``ok``, ``problems``,
``refusals_added`` (and ``no_verdict: true`` with a ``no_verdict:`` problem when a --gpu run got no verdict: GPU
lock / IPC fault; retry).
"""

from __future__ import annotations

import argparse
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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import contract_stage as CS  # noqa: E402
import fuse_gate as FG  # noqa: E402
import ut_manifest as UM  # noqa: E402

TEMPLATE_DIR = os.path.join(os.path.dirname(HERE), "knowledge", "handback_template")
HANDBACK_SCHEMA = "mk.handback/1"
UT_RESULT_SCHEMA = "mk.handback_ut_result/1"
FILES = ("support.json", "init.py", "ut_result.json", "notes.md")
MANIFEST = "handback.json"
# support.json: the KF template's keys and their JSON types (KF MonoKernel UT interface spec §4.3, template support.json)
# + required_gpu_count (ours, added to the template next to tp: KF's multi-GPU check reads it; world_size below)
SUPPORT_TYPES = {"phases": list, "widths": list, "max_context": int, "tp": list, "ep": list,
                 "required_gpu_count": int, "dtypes": dict, "layers": (list, str), "refusals": list}
# V3 extension keys (ours, after the KF keys; not in the template): the framework build the kernel was
# frozen, built and checked on (Freeze's meta.framework) and the KV layout it addresses (kernel_src/mk_kv_layout.json
# + the mk_guard.json tensor specs mk_runtime.guard enforces). Both required; any other key is still refused.
# (+ spec_decode: an MTP target_verify task's k / q / request counts, written by pack for a verify task only, so a
# decode task's support.json keys are unchanged)
SUPPORT_EXT_TYPES = {"framework": dict, "kv_layout": dict}
SUPPORT_OPT_TYPES = {"spec_decode": dict}
# Attention backends whose engine-core KV cache is K/V-outermost (LHBNC) for a single-spec model. The contract's
# kv_write.layout.kv_strides are the captured page's contiguous strides (block outermost): a kernel built on them
# reads the wrong KV inside such a server (design v3 §7.3 #2; the R5 issue: the contract kv_strides assume block-outermost pages;
# knowledge/backends/vllm/ROCM_ATTN.json decode_attention kv_strides: Qwen3 stride(1) = num_blocks x page).
LHBNC_BACKENDS = {"vllm": {"ROCM_ATTN"}}
LHBNC_NAMES = ("LHBNC", "KV_OUTERMOST")
BLOCK_OUTERMOST_NAMES = ("LBHNC", "BLOCK_OUTERMOST", "NHD", "HND")
FALLBACK_TOL = 1e-12
REFUSAL_FALLBACK = "native"


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path, obj, indent=1):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=indent, default=str)
        fh.write("\n")
    os.replace(path + ".tmp", path)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _slug(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s or ""))


def _files(root):
    """Relative paths of every file under ``root`` (caches excluded), sorted."""
    out = []
    for d, dirs, fs in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        out += [os.path.relpath(os.path.join(d, f), root) for f in fs if not f.endswith(".pyc")]
    return sorted(out)


def _layer(task):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    bind = meta.get("candidate_bind") or {}
    if not meta.get("layer_kind") or not bind.get("file") or not bind.get("impl_attr") or not bind.get("target"):
        raise SystemExit(f"{task}/meta.json: no layer_kind / candidate_bind (file, impl_attr, target): not a layer task")
    return meta, meta["layer_kind"], bind


DEPLOY_CHECK_NOT_RUN = ("the kernel was gated under the freeze regime only: no layer-harness leg ran it under the "
                        "deployment regime (its native is nondeterministic there and its reference would be rebuilt "
                        "for that regime); the land / serving A/B on deploy_regime is the first check there "
                        "(docs/handback.md 2.1)")


def deploy_check(freeze, deploy):
    """A3: what checked the kernel under the deployment regime. ``same_regime`` when the two regimes are equal (the
    gates ran it); else ``not_run`` + ``required`` + ``reason``: the consumer must not read the handback as validated
    under ``deploy_regime``."""
    if deploy == freeze:
        return {"status": "same_regime"}
    return {"status": "not_run", "required": True, "by": "land / serving A/B", "reason": DEPLOY_CHECK_NOT_RUN}


def regimes_of(task, meta):
    """A3: ``{"freeze_regime", "deploy_regime", "deploy_regime_source", "deploy_regime_check"}`` of a layer task. The
    freeze regime is the one the UT ran (``meta.regime`` serve_flags / env); the deployment regime is the one the land /
    serving A/B must run the installed kernel under: ``meta.deploy_regime``, else ``freeze_spec.json``
    ``deploy_regime`` / ``kf.deploy_regime``, else (a task frozen before A3) the freeze regime itself;
    ``deploy_regime_check`` (``deploy_check``) says the kernel was not run under a different deployment regime."""
    reg = meta.get("regime") or {}
    freeze = {"serve_flags": list(reg.get("serve_flags") or []), "env": dict(reg.get("env") or {})}
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    deploy, src = freeze, "meta.regime (no deploy_regime)"
    for s, d in (("meta.deploy_regime", meta.get("deploy_regime")),
                 ("freeze_spec.deploy_regime", spec.get("deploy_regime")),
                 ("freeze_spec.kf.deploy_regime", (spec.get("kf") or {}).get("deploy_regime"))):
        if isinstance(d, dict) and isinstance(d.get("serve_flags"), list):
            deploy, src = {"serve_flags": list(d["serve_flags"]), "env": dict(d.get("env") or {})}, s
            break
    return {"freeze_regime": freeze, "deploy_regime": deploy, "deploy_regime_source": src,
            "deploy_regime_check": deploy_check(freeze, deploy)}


def _uniq(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


# ---------------------------------------------------------------------------
# refusals and support.json
# ---------------------------------------------------------------------------

def contract_dir(task, kind, eval_dir=None, contract=None):
    """The Contract dir: ``--contract``, else ``<eval_dir>/contracts/<kind>``, else the task's own eval dir's."""
    if contract:
        return os.path.abspath(contract)
    cands = ([os.path.join(os.path.abspath(eval_dir), "contracts", _slug(kind))] if eval_dir else []) \
        + [FG.default_contract(task, kind)]
    return next((c for c in cands if os.path.isfile(os.path.join(c, CS.REFUSALS_FILE))), cands[0])


def _ints(xs):
    return [int(x) for x in xs or []]


def _phases(task):
    man = _json(os.path.join(task, "ut_manifest.json"), {}) or {}
    regs = _uniq(str(c.get("regime")) for c in man.get("layer_cases") or [] if c.get("regime"))
    return regs or ["decode"]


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


def _kv_caches(task):
    kv = _json(os.path.join(task, "facts", "kv.json"), {}) or {}
    return [c for c in kv.get("caches") or [] if isinstance(c, dict) and c.get("status") != "no_cache"]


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


def freeze_refusals(phases, widths, max_context, tp, fw=None, excluded_step_types=(), verify=None):
    """The out-of-range cases every handback refuses, from the freeze params (the adapter's eligibility); with a
    framework ``version`` in ``fw`` (meta.framework), every other build of it (mk_runtime.guard). ``fw`` a list (W1:
    a desc kernel's ``support.json`` framework, the shim ranges): every build outside each entry's ``versions``.
    ``excluded_step_types`` (K3: freeze_spec kf.excluded_step_types): one refusal per KF step type by its KF name."""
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
    if phases == ["decode"]:
        rs.append({"what": "prefill / extend", "reason": "only decode steps were frozen and checked", "source": "freeze"})
    elif verify and set(phases) <= {"decode", "target_verify"}:
        # D1: a task frozen with --spec-k (meta.verify)
        k = int(verify["k"])
        rs.append({"what": "prefill / extend", "reason": "only decode / target_verify steps were frozen and checked",
                   "source": "freeze"})
        rs.append({"what": f"num_speculative_tokens != {k}",
                   "reason": f"target_verify was frozen and checked with q = {k + 1} tokens per request only "
                             "(mk_guard.json spec_decode)", "source": "freeze"})
        rs.append({"what": f"target_verify rows with fewer than {k + 1} tokens or mixed with prefill rows",
                   "reason": "only uniform pure verify batches were frozen and checked", "source": "freeze"})
        if "decode" not in phases:
            rs.append({"what": "decode (one token per request, no speculative decode)",
                       "reason": "only target_verify steps were frozen and checked", "source": "freeze"})
    if verify:
        # D1: refused per phase -- a decode width and a verify batch's token count T = requests x q never stand in for
        # each other (a decode batch of T sequences was not frozen because some verify batch has T tokens)
        q = int(verify["k"]) + 1
        reqs = sorted(int(r) for r in verify.get("reqs") or [])
        dec = sorted(int(w) for w in verify.get("decode_widths") or [])
        rs += [{"what": str(st), "reason": f"KF step_type not frozen or checked (the task froze {', '.join(phases)} "
                                          "only); freeze_spec kf.excluded_cases", "source": "kf"}
               for st in excluded_step_types]
        if "decode" in phases:
            rs.append({"what": f"decode width not in {dec}",
                       "reason": "only these decode widths were frozen, contracted and checked", "source": "freeze"})
        rs.append({"what": f"target_verify requests not in {reqs} (tokens not in {[r * q for r in reqs]})",
                   "reason": f"only these verify batches (requests x q = {q} tokens) were frozen and checked",
                   "source": "freeze"})
    else:
        rs += [{"what": str(st), "reason": "KF step_type not frozen or checked (decode only); freeze_spec "
                                          "kf.excluded_cases", "source": "kf"} for st in excluded_step_types]
        rs.append({"what": f"width not in {widths}", "reason": "only these decode widths were frozen, contracted and "
                                                               "checked", "source": "freeze"})
    rs += [{"what": f"tp != {tp}", "reason": "the kernel is built and checked for one TP group size", "source": "freeze"},
           {"what": f"context > {max_context}", "reason": "no context bucket above it was frozen and checked",
            "source": "freeze"},
           {"what": "expert parallel (ep > 1)", "reason": "the layer task runs tensor parallel only", "source": "freeze"}]
    return [dict(r, fallback=REFUSAL_FALLBACK) for r in rs]


def kv_layout_of(ks):
    """support.json ``kv_layout``: ``ks``/mk_kv_layout.json without its ``why`` + ``runtime_check`` = the
    mk_guard.json tensor specs (None without one)."""
    kvl = _json(os.path.join(ks, FG.KV_LAYOUT_FILE), {}) if ks else {}
    out = {k: v for k, v in (kvl if isinstance(kvl, dict) else {}).items() if k != "why"}
    guard = _json(os.path.join(ks, FG.GUARD_FILE)) if ks else None
    out["runtime_check"] = (guard.get("tensors") or None) if isinstance(guard, dict) else None
    return out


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


def world_size(meta):
    """support.json ``required_gpu_count``: the process count of the frozen layer task = ``meta.tp``, since a layer
    task runs one TP group with dp = ep = 1. If EP / DP is ever supported this is the world size tp x dp (vLLM /
    SGLang EP reuses the TP x DP ranks), never tp x ep."""
    return int(meta.get("tp") or 1)


def support_of(task, meta, contract, refusals, ks=None):
    """support.json from the freeze params of ``task``, the contract's widths / max_context and ``refusals`` (the
    contract's + the LHBNC one), + the V3 extension keys (framework stamp, kv layout of kernel_src ``ks``, default
    the task's); returns (support, full refusal records)."""
    sj = _json(os.path.join(contract, "stages.json"), {}) if contract else {}
    sj = sj if isinstance(sj, dict) else {}
    widths = _ints(meta.get("widths")) or [1]
    ver = meta.get("verify") if isinstance(meta.get("verify"), dict) and meta["verify"].get("k") else None
    if sj.get("widths") and not ver:
        # a verify task's widths are TOKEN widths (requests x q) of its target_verify cases: a decode Contract's
        # widths_feasible ([1]) are decode widths and do not narrow them (the task's own frozen cases do)
        widths = [w for w in widths if w in set(_ints(sj["widths"]))]
    ctxs = _ints(meta.get("context_buckets"))
    max_context = max(ctxs) if ctxs else 0
    if isinstance(sj.get("max_context"), int) and sj["max_context"] > 0:
        max_context = min(max_context, sj["max_context"]) if max_context else sj["max_context"]
    tp = world_size(meta)      # dp = ep = 1: the TP group size is the world size
    phases = _phases(task)
    dfw = desc_framework(ks or os.path.join(task, "kernel_src"))     # W1: a desc kernel's shim ranges, else None
    full = freeze_refusals(phases, widths, max_context, tp, dfw if dfw is not None else meta.get("framework"),
                           UM.excluded_step_types(task), verify=meta.get("verify")) + [dict(r) for r in refusals]
    support = {"phases": phases, "widths": widths, "max_context": int(max_context), "tp": [tp], "ep": [1],
               "required_gpu_count": tp, "dtypes": dtypes_of(task, meta),
               "layers": _ints(meta.get("layer_indices")) or [int(meta.get("representative_index") or 0)],
               "refusals": _uniq(r["what"] for r in full),
               "framework": dfw if dfw is not None else FG.framework_stamp(meta),
               "kv_layout": kv_layout_of(ks or os.path.join(task, "kernel_src"))}
    if ver:     # D1: widths are TOKEN widths of verify batches (requests x q); only a verify task has the key
        support["spec_decode"] = {"num_speculative_tokens": int(ver["k"]), "q": int(ver["k"]) + 1,
                                  "reqs": _ints(ver.get("reqs")), "decode_widths": _ints(ver.get("decode_widths"))}
    return support, full


# ---------------------------------------------------------------------------
# §7.3 #2: LHBNC
# ---------------------------------------------------------------------------

def _serve_flag(flags, name):
    flags = flags.split() if isinstance(flags, str) else [str(x) for x in flags or []]
    for i, f in enumerate(flags):
        if f == name and i + 1 < len(flags):
            return flags[i + 1]
        if f.startswith(name + "="):
            return f.split("=", 1)[1]
    return None


def attention_backend(task, meta, contract=None):
    """``(name, source)`` of the layer's attention backend as the frozen task records it: meta.regime
    (attn_backend / attention_backend / engine / --attention-backend / VLLM_ATTENTION_BACKEND), a capture
    server.log (dev-tree tasks only; UT-lite writes none; contract_aliases.parse_attn_backend), then the Contract's
    draft_report.json ``backends``. (None, None) when nothing says."""
    import contract_aliases as CA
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
    eval_dir = FG.eval_dir_of(task)
    for log in (os.path.join(eval_dir, "capture", os.path.basename(os.path.abspath(task)), "server.log"),
                os.path.join(task, "server.log")):
        if os.path.isfile(log):
            with open(log, errors="replace") as fh:
                lines = [ln for ln in fh if "Using " in ln or "Overriding with " in ln][-40:]
            name, _ = CA.parse_attn_backend(lines)
            if name:
                return name, log
    if contract:
        rep = _json(os.path.join(contract, "draft_report.json"), {}) or {}
        be = rep.get("backends") or {}
        raw = be.get("attn_raw") or str(be.get("attn_table") or "").split("/", 1)[-1]
        if raw:
            return raw, os.path.join(contract, "draft_report.json")
    return None, None


def _recorded_layout(task, meta):
    reg = meta.get("regime") or {}
    for src, v in (("meta.regime.kv_cache_layout", reg.get("kv_cache_layout")), ("meta.kv_layout", meta.get("kv_layout"))):
        if isinstance(v, str) and v:
            return v, src
    for c in _kv_caches(task):
        if isinstance(c.get("kv_layout"), str) and c["kv_layout"]:
            return c["kv_layout"], "facts/kv.json caches[].kv_layout"
    return None, None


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


# ---------------------------------------------------------------------------
# the accept report
# ---------------------------------------------------------------------------

def accepted_state(task, accept, eval_dir):
    """``(record, gate, problems)``: the install record of the kernel_src installed in ``task`` (walkback's winner,
    else the fused seed's ``fuse_gate install``) and its gate result."""
    task = os.path.abspath(task)
    now = FG.tree_sha(os.path.join(task, "kernel_src"))
    problems, rec, how = [], None, None
    wb = _json(os.path.join(accept, "walkback.json")) if os.path.isdir(accept) else _json(accept)
    if isinstance(wb, dict) and isinstance(wb.get("installed"), dict):
        rec, how = wb["installed"], "walkback installed"
    else:
        if not isinstance(wb, dict):
            problems.append(f"{accept}: no walkback.json (the fuse_gate.py walkback --out dir)")
        if os.path.isdir(accept):
            cands = [os.path.join(accept, "install.json")] + sorted(glob.glob(os.path.join(accept, "wb*", "install.json")))
        else:   # e.g. --accept <fuse|direct gate.json>: fuse_gate install writes install.json next to the gate
            cands = [os.path.join(os.path.dirname(accept), "install.json")]
        for route in ("fuse", "direct"):
            cands += sorted(glob.glob(os.path.join(os.path.abspath(eval_dir), route, "*", "install.json")))
        for p in cands:
            r = _json(p)
            if isinstance(r, dict) and r.get("ok") and os.path.abspath(r.get("task_dir") or "") == task \
                    and r.get("kernel_src_sha") == now:
                walked = isinstance(wb, dict) and os.path.isdir(accept)
                rec, how = r, f"fused seed ({'walkback installed nothing' if walked else 'no walkback'}: {p})"
                problems = []
                break
        if rec is None:
            problems.append("no install record of the kernel_src installed in the task: walkback installed nothing and no "
                            f"fuse_gate install.json (next to / under {accept}, {eval_dir}/fuse/*/, {eval_dir}/direct/*/) "
                            "matches it")
            return None, None, problems
    if os.path.abspath(rec.get("task_dir") or "") != task:
        problems.append(f"the accept report installed into {rec.get('task_dir')}, not {task}")
    if rec.get("kernel_src_sha") != now:
        problems.append(f"{task}/kernel_src changed since it was installed (sha {now[:12]} != recorded "
                        f"{str(rec.get('kernel_src_sha'))[:12]})")
    gate = _json(rec.get("gate") or "")
    if not isinstance(gate, dict):
        problems.append(f"the install record's gate {rec.get('gate')} is not readable")
    else:
        if not gate.get("ok") or gate.get("quick") or gate.get("static_only"):
            problems.append(f"{rec.get('gate')}: not a passing full check")
        if gate.get("kernel_src_sha") != rec.get("kernel_src_sha"):
            problems.append(f"{rec.get('gate')}: checked kernel_src sha {str(gate.get('kernel_src_sha'))[:12]}, "
                            f"not the installed {str(rec.get('kernel_src_sha'))[:12]}")
    rec = dict(rec, how=how)
    return rec, gate, problems


def ut_result_of(task, gate, rec, ks_sha, required_gpu_count):
    run = _json(os.path.join(task, "run", "ut_result.json"), {}) or {}
    l1 = (gate.get("checks") or {}).get("l1") or {}
    out = {"schema": UT_RESULT_SCHEMA, "status": "PASS" if gate.get("ok") else "FAIL",
            "kernel_src_sha256": ks_sha, "kernel_src_hash": "fuse_gate.tree_sha: sha256 over (relative path, file sha256) "
                                                             "of kernel_src/, __pycache__ and *.pyc excluded",
            "layer_kind": gate.get("layer_kind"), "phase": gate.get("phase"),
            "correctness": l1.get("correctness"), "speedup": gate.get("speedup"), "speedup_vs": "native",
            "launches_per_layer": gate.get("launches_per_layer"),
            "native_launches_per_layer": gate.get("native_launches_per_layer"),
            "checks": gate.get("checks"), "warnings": gate.get("warnings") or [], "checked_at": gate.get("checked_at"),
            "gate": rec.get("gate"), "accepted": rec.get("how"), "required_gpu_count": required_gpu_count,
            "task": {k: run.get(k) for k in ("status", "task_sha256", "manifest_sha256", "tol", "baseline_noise",
                                             "required_gpu_count", "ut_mode", "input_source")},
            "kv_write_rule": "at most one code of the cache format (harness_lib.correct_kv_cache; design v3 §7.3 #5)"}
    if run.get("excluded_step_types"):    # K3: the KF step types the task did not freeze; absent otherwise
        out["task"]["excluded_step_types"] = out["excluded_step_types"] = list(run["excluded_step_types"])
    return out


# ---------------------------------------------------------------------------
# generated files
# ---------------------------------------------------------------------------

def _template_doc(name):
    try:
        with open(os.path.join(TEMPLATE_DIR, name)) as fh:
            return ast.get_docstring(ast.parse(fh.read())) or ""
    except (OSError, SyntaxError):
        return ""


INIT_DESC = '''

def _desc_shim():
    """W1 desc kernel: ``(entry, refusal)`` -- the support.json framework entry whose vendored shim ``matches`` the
    installed version (refusal None), else (None, "<name> other than <versions>"): the kernel is then refused here
    and by mk_runtime.guard at admit (native)."""
    import json
    from mk_runtime import desc, guard
    # the support.json mk_runtime.guard reads: next to kernel_src (also in a flat install: the flat dir's parent)
    with open(os.path.join(os.path.dirname(_KS), "support.json")) as fh:
        fw = json.load(fh).get("framework")
    fw = fw if isinstance(fw, list) else []
    for e in fw:
        mod, _ = desc.load_shim(_KS, e.get("shim"))
        if mod is not None and mod.matches(guard.installed_framework(e.get("name")).get("version")):
            return e, None
    return None, "; ".join(f"{e.get('name')} other than {', '.join(e.get('versions') or [])}" for e in fw)
'''


def init_py(kind, desc=False):
    """init.py; ``desc`` (W1, a desc kernel): prepare first picks the shim (``_desc_shim``) and, when none covers the
    installed framework, refuses -- one ``[mk_guard] REFUSED framework`` line, ``guard.prepare`` (logged), returns
    ``{"refused": ...}`` without importing the kernel. Without ``desc`` the text is the V3 one, unchanged."""
    doc = _template_doc("init.py").strip()
    mod = f"mk_{kind}"
    if desc:
        return init_py(kind).replace('''

def prepare(ctx):
    if _KS not in sys.path:
        sys.path.insert(0, _KS)
''', INIT_DESC + '''

def prepare(ctx):
    if _KS not in sys.path:
        sys.path.insert(0, _KS)
    entry, refusal = _desc_shim()
    if entry is None:
        from mk_runtime import guard
        print(f"[mk_guard] REFUSED framework: {refusal} -> native [{_KS}]", file=sys.stderr, flush=True)
        guard.prepare(_KS, ctx)
        return {"refused": refusal}
''')
    return f'''"""{doc}

This handback (design v3 §7.3 #3, see notes.md): warm-up only. The kernel still initialises lazily on its first
eligible call (weight tables, buffers, peer group, launcher); prepare(ctx) runs mk_runtime.guard.prepare (the
installed framework against the stamp in support.json / kernel_src/mk_guard.json), imports the fused kernel module
``{mod}`` from kernel_src/ and calls its own ``prepare(ctx)`` when it has one."""

import importlib
import os
import sys

# K2: kernel_src/ next to this file (the handback layout), else this file's own dir (kernel_src installed flat)
_HERE = os.path.dirname(os.path.abspath(__file__))
_KS = os.path.join(_HERE, "kernel_src") if os.path.isdir(os.path.join(_HERE, "kernel_src")) else _HERE


def prepare(ctx):
    if _KS not in sys.path:
        sys.path.insert(0, _KS)
    if os.path.isfile(os.path.join(_KS, "mk_runtime", "guard.py")):
        # V3: the framework build against support.json / mk_guard.json, once per TP worker (logged; a mismatch makes
        # the adapter fall back to native; MK_ALLOW_FRAMEWORK_MISMATCH=1 is for re-gating only)
        from mk_runtime import guard
        guard.prepare(_KS, ctx)
    mod = importlib.import_module("{mod}")
    fn = getattr(mod, "prepare", None)
    return fn(ctx) if callable(fn) else None
'''


def _template_headings():
    try:
        with open(os.path.join(TEMPLATE_DIR, "notes.md")) as fh:
            return [ln[2:].strip() for ln in fh if ln.startswith("- ")]
    except OSError:
        return []


def _fw_line(meta):
    fw = meta.get("framework") or {}
    bits = [f"{k} {str(fw[k])[:12] if k == 'src_commit' else fw[k]}" for k in ("commit", "src_commit", "image_digest")
            if fw.get(k)]
    return f"{fw.get('name') or '?'} {fw.get('version') or '(version not recorded)'}" + (f" ({', '.join(bits)})" if bits else "")


def notes_md(kind, task, contract, gate, support, refusals, lhbnc):
    heads = _template_headings() + [""] * 4
    sj = (_json(os.path.join(contract, "stages.json"), {}) if contract else {}) or {}
    stages = CS.stage_list(sj) if isinstance(sj, dict) else []
    num = (sj.get("numerics") or {}) if isinstance(sj, dict) else {}
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    lines = [f"# notes.md: {kind}", "", f"## {heads[0]}", ""]
    if stages:
        lines += [f"- `{s.get('id')}`: {s.get('native_op') or ''}".rstrip(": ") for s in stages]
    else:
        lines.append("- (no stages.json in the contract dir)")
    lines += ["", f"fused into one kernel: {gate.get('launches_per_layer')} launch(es) per layer "
                  f"(native: {gate.get('native_launches_per_layer')}); speedup vs native {gate.get('speedup')} "
                  f"(gate phase {gate.get('phase')}).",
              "", f"## {heads[1]}", "", "(agent: tiling, communication, data hand-off between stages)",
              "", f"## {heads[2]}", "",
              f"- layer tol {meta.get('tol')} (numerics.layer_tol {num.get('layer_tol', (meta.get('numerics') or {}).get('layer_tol'))})",
              "- KV writes: judged at most one code of the cache format apart from native (fused GEMM accumulation "
              "order); KF's bit-exact rule is to be agreed (design v3 §7.3 #5)",
              "- init.py is a warm-up only: the kernel still initialises lazily on its first eligible call; the "
              "process-level prepare(ctx) split is pending (design v3 §7.3 #3)",
              f"- built and checked on {_fw_line(meta)}: on any other build the adapter falls back to native "
              "(mk_runtime.guard, support.json framework); MK_ALLOW_FRAMEWORK_MISMATCH=1 skips that comparison for "
              "re-gating on a new UT only; the KV layout (support.json kv_layout) is self-checked on the first "
              "eligible call of every layer and is never skipped",
              "- engagement proof: on its first layer call every TP worker prints one line `[mk_guard] {\"event\": "
              "\"engaged\", ...}` (or `\"refused\"` with the reason and `\"fallback\": \"native\"`) to stderr; "
              "the integrator requires the `engaged` line of every TP worker in the serving log "
              "(`mk_runtime.guard.parse_engagement`); no line at all means the adapter never ran (the overlay is not "
              "installed); the weight paths the kernel reads (kernel_src/mk_guard.json weights) and its lazy init are "
              "checked there too: a renamed weight, an init exception or a failed first launch is a refusal (native) on every "
              "TP rank, never a crash"]
    rg = regimes_of(task, meta)
    if rg["deploy_regime"] != rg["freeze_regime"]:   # A3: only for a task frozen under its own (deterministic) regime
        fz, dp = rg["freeze_regime"], rg["deploy_regime"]
        lines.append(f"- judged under the freeze regime (env {fz['env']}, serve flags {' '.join(fz['serve_flags'])}), "
                     f"deployed under the deployment regime (env {dp['env']}, serve flags "
                     f"{' '.join(dp['serve_flags'])}; handback.json deploy_regime): the land / serving A/B runs the "
                     "deployment regime, where the native layers around this kernel are not deterministic. NOT yet "
                     "checked under the deployment regime (handback.json deploy_regime_check: not_run): the A/B's "
                     "output agreement is the first check there")
    lines += ["", f"## {heads[3]}", ""]
    lines += [f"- {r['what']}: {r.get('reason') or ''} (fallback {r.get('fallback', REFUSAL_FALLBACK)})" for r in refusals]
    if lhbnc.get("lhbnc"):
        lines.append(f"- NOTE: {lhbnc['refusal']['what']}: the handback check fails on this backend until the contract "
                     "derivation of the KV layout is fixed")
    lines += ["", f"supported: widths {support['widths']}, max_context {support['max_context']}, tp {support['tp']}, "
                  f"phases {support['phases']}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# K2: the kernel_src locator (pack's delivery rewrite, check's flat import)
# ---------------------------------------------------------------------------

REWRITE_RULE = "k2_locate/1"
_SELF_DIR = "os.path.dirname(os.path.abspath(__file__))"
_TWO_UP = "os.path.dirname(os.path.dirname(os.path.abspath(__file__)))"
_ENV_OR_UP = f'os.environ.get("MK_TASK_DIR") or {_TWO_UP}'
_K2_KS = ('(_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py")) else '
          'os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))')


def _expr_dump(src):
    return ast.dump(ast.parse(src, mode="eval").body)


# the legacy right-hand sides pack rewrites (compared as ASTs: line breaks and spacing do not matter):
#   env  -- X = os.path.join(MK_TASK_DIR or ../.., "kernel_src")   (mk_adapter.py, mk_stages.py, the L0 shim)
#   stub -- X = os.path.join(../.., "kernel_src")                  (freeze_layer.render_stub)
#   pair -- _task_dir = MK_TASK_DIR or ../..; X = os.path.join(_task_dir, "kernel_src")   (op template mk_stage.py)
LEGACY_KS = {"env": _expr_dump(f'os.path.join({_ENV_OR_UP}, "kernel_src")'),
             "stub": _expr_dump(f'os.path.join({_TWO_UP}, "kernel_src")')}
LEGACY_TASK_DIR = _expr_dump(_ENV_OR_UP)
CANON_SELF = _expr_dump(_SELF_DIR)
CANON_KS = _expr_dump(_K2_KS)
# modules a flat import stubs when the host lacks them (CPU check; check --gpu imports the real ones): the frameworks,
# their kernel libraries, torch and flydsl (plus the root of candidate_bind.target's module)
FLAT_STUB_ROOTS = ("vllm", "sglang", "aiter", "triton", "torch", "flydsl")


def _top_stmts(body):
    """Module-level statements, also those inside top-level if / try / with / for blocks (never a def / class)."""
    for n in body:
        yield n
        for field in ("body", "orelse", "finalbody"):
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield from _top_stmts(getattr(n, field, None) or [])
        for h in getattr(n, "handlers", None) or []:
            yield from _top_stmts(h.body)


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


def _loads_of(tree, name):
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load))


def _lines(text):
    """``text`` split after each universal newline only (``\\n``, ``\\r\\n``, a lone ``\\r``), endings kept: the line
    numbering of ``ast`` (``str.splitlines`` also breaks on ``\\x0b \\x0c \\x1c-\\x1e \\x85 \\u2028 \\u2029``)."""
    return io.StringIO(text, newline="").readlines()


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


def revert_locator(text, spans):
    """``text`` with each recorded span (``rewrite_locator``) put back. ValueError on a span that does not fit."""
    lines = _lines(text)
    for s in sorted(spans or [], key=lambda s: -int(s["line"])):
        a, n = int(s["line"]) - 1, int(s["n"])
        if a < 0 or n < 1 or a + n > len(lines) or not isinstance(s.get("text"), str):
            raise ValueError(f"span {s.get('line')}+{s.get('n')} does not fit the file ({len(lines)} lines)")
        lines[a:a + n] = [s["text"]]
    return "".join(lines)


def _read_text(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return fh.read()


def _write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def _text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _py_files(ks):
    return [rel for rel in _files(ks) if rel.endswith(".py")]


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


def _module_file(root, dotted):
    base = os.path.join(root, *dotted.split("."))
    for p in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(p):
            return p
    return None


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


# ---------------------------------------------------------------------------
# pack
# ---------------------------------------------------------------------------

def pack(task, eval_dir, accept, out, contract=None):
    task, eval_dir, accept, out = (os.path.abspath(p) for p in (task, eval_dir, accept, out))
    meta, kind, bind = _layer(task)
    res = {"ok": False, "out": out, "task": task, "problems": [], "warnings": []}
    rec, gate, problems = accepted_state(task, accept, eval_dir)
    res["problems"] += problems
    contract = contract_dir(task, kind, eval_dir, contract)
    refusals, rp = CS.load_refusals(contract)
    res["problems"] += [f"contract {contract}: {p}" for p in rp]
    if res["problems"]:
        return res
    try:    # K3 defence: a non-decode case in the task is refused here, never packed as decode
        UM.require_decode_task(task, "handback pack")
    except RuntimeError as exc:
        res["problems"].append(str(exc))
        return res
    lh = lhbnc_check(task, meta, contract)
    res["warnings"] += lh["warnings"]
    extra = [lh["refusal"]] if lh["refusal"] else []
    support, full = support_of(task, meta, contract, [dict(r, source="contract") for r in refusals] + extra)
    tmp = out + ".packing"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    shutil.copytree(os.path.join(task, "kernel_src"), os.path.join(tmp, "kernel_src"), symlinks=False,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    ks_sha = FG.tree_sha(os.path.join(tmp, "kernel_src"))
    if ks_sha != rec.get("kernel_src_sha"):
        shutil.rmtree(tmp, ignore_errors=True)
        res["problems"].append(f"the copied kernel_src hashes {ks_sha[:12]}, not the installed {rec.get('kernel_src_sha', '')[:12]}")
        return res
    # K2: the legacy kernel_src locators of an old install become the canonical one, in the copy only; recorded so
    # check can revert them to the gated tree (nothing recorded when nothing was rewritten)
    rewritten, rw_warnings = delivery_rewrite(os.path.join(tmp, "kernel_src"))
    res["warnings"] += rw_warnings
    rewrite = {}
    if rewritten:
        rewrite = {"gated_kernel_src_sha256": ks_sha,
                   "delivery_rewrite": {"rule": REWRITE_RULE, "files": rewritten}}
        ks_sha = FG.tree_sha(os.path.join(tmp, "kernel_src"))
    _write_json(os.path.join(tmp, "support.json"), support)
    with open(os.path.join(tmp, "init.py"), "w") as fh:
        fh.write(init_py(kind, desc=desc_framework(os.path.join(tmp, "kernel_src")) is not None))
    _write_json(os.path.join(tmp, "ut_result.json"),
                dict(ut_result_of(task, gate, rec, ks_sha, support["required_gpu_count"]), **rewrite))
    with open(os.path.join(tmp, "notes.md"), "w") as fh:
        fh.write(notes_md(kind, task, contract, gate, support, full, lh))
    files = {rel: _sha(os.path.join(tmp, rel)) for rel in _files(tmp)}
    manifest = {
        "schema": HANDBACK_SCHEMA, "layer_kind": kind, "task": task, "eval_dir": eval_dir,
        "candidate_bind": bind, "kernel_src_sha256": ks_sha, "files": files,
        "sources": {
            "kernel_src": {"from": os.path.join(task, "kernel_src"), "accepted": rec.get("how"),
                           "install_record": {k: rec.get(k) for k in ("gate", "workspace", "kernel_src_sha", "phase",
                                                                      "speedup", "installed_at")},
                           "accept_report": accept},
            "support.json": {"freeze": os.path.join(task, "meta.json"), "contract": contract,
                             "refusals_file": os.path.join(contract, CS.REFUSALS_FILE),
                             "framework": os.path.join(task, "meta.json"),
                             "kv_layout": [f"kernel_src/{FG.KV_LAYOUT_FILE}", f"kernel_src/{FG.GUARD_FILE}"],
                             "required_gpu_count": [os.path.join(task, "meta.json"),
                                                    os.path.join(task, "run", "requested_kernel.json")]},
            "init.py": {"template": "knowledge/handback_template/init.py", "mode": "warm-up (design v3 §7.3 #3)"},
            "ut_result.json": {"gate": rec.get("gate"), "task_run": os.path.join(task, "run", "ut_result.json")},
            "notes.md": {"template": "knowledge/handback_template/notes.md", "draft": True}},
        "refusals": full, "lhbnc": {k: v for k, v in lh.items() if k != "warnings"},
        **regimes_of(task, meta), "packed_at": time.time(), **rewrite}
    _write_json(os.path.join(tmp, MANIFEST), manifest)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.rename(tmp, out)
    res.update(ok=True, kernel_src_sha256=ks_sha, files=sorted(files) + [MANIFEST], support=support,
               refusals=[r["what"] for r in full], lhbnc=lh["lhbnc"], accepted=rec.get("how"),
               speedup=gate.get("speedup"), deploy_regime=manifest["deploy_regime"],
               deploy_regime_check=manifest["deploy_regime_check"])
    if rewrite:
        res.update(gated_kernel_src_sha256=rewrite["gated_kernel_src_sha256"], delivery_rewrite=sorted(rewritten))
    return res


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------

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


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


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
    for k, t in SUPPORT_OPT_TYPES.items():
        if k in support and not isinstance(support[k], t):
            problems.append(f"support.json: {k} is {type(support[k]).__name__}")
    extra = sorted(set(support) - set(keys) - set(SUPPORT_EXT_TYPES) - set(SUPPORT_OPT_TYPES))
    if extra:
        problems.append(f"support.json: keys outside the KF template {extra}")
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


def _world_size_problems(support):
    """support.json ``required_gpu_count`` is the world size of its ``tp`` / ``ep`` (``world_size``): tp ==
    [required_gpu_count] while ep == [1]. Run by check after the schema holds, next to (not instead of) the freeze
    compare, so a wrong tp still reports ``support.json tp``."""
    g = support["required_gpu_count"]
    if support["tp"] != [g] or support["ep"] != [1]:
        return [f"support.json required_gpu_count {g} is not the world size: tp {support['tp']!r} must be [{g}] "
                f"with ep {support['ep']!r} == [1]"]
    return []


def check(handback, task, gpu=False, work=None, fallback_tol=FALLBACK_TOL):
    handback, task = os.path.abspath(handback), os.path.abspath(task)
    meta, kind, bind = _layer(task)
    res = {"ok": False, "handback": handback, "task": task, "problems": [], "warnings": [], "refusals_added": [],
           "gpu": None}
    P = res["problems"]
    missing = [f for f in ("kernel_src",) + FILES + (MANIFEST,) if not os.path.exists(os.path.join(handback, f))]
    if missing:
        P.append(f"missing {missing}")
    man = _json(os.path.join(handback, MANIFEST))
    if os.path.exists(os.path.join(handback, MANIFEST)) and not (isinstance(man, dict) and man.get("schema") == HANDBACK_SCHEMA):
        P.append(f"{MANIFEST}: not a {HANDBACK_SCHEMA} manifest")
        man = None
    man = man or {}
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
                # the gate ut_result.json names: independent evidence that this sha passed a full check
                if ut.get("gate"):
                    g = _json(ut["gate"])
                    if not os.path.exists(ut["gate"]):
                        res["warnings"].append(f"ut_result.json gate {ut['gate']} is gone: the sha256 is not re-checked "
                                               "against it")
                    elif not isinstance(g, dict):
                        P.append(f"ut_result.json gate {ut['gate']} is not readable")
                    else:
                        if not g.get("ok") or g.get("quick") or g.get("static_only"):
                            P.append(f"ut_result.json gate {ut['gate']}: not a passing full check")
                        if g.get("kernel_src_sha") != gated:
                            P.append(f"ut_result.json gate {ut['gate']} checked kernel_src sha "
                                     f"{str(g.get('kernel_src_sha'))[:12]}, {what} {gated[:12]}")
    # support.json: schema, then against freeze params + refusals
    support = _json(os.path.join(handback, "support.json"))
    contract = ((man.get("sources") or {}).get("support.json") or {}).get("contract") \
        or contract_dir(task, kind, man.get("eval_dir"))
    lh = lhbnc_check(task, meta, contract)
    res["warnings"] += lh["warnings"]
    res["lhbnc"] = {k: v for k, v in lh.items() if k not in ("warnings", "refusal")}
    if os.path.exists(os.path.join(handback, "support.json")):
        sp = _schema_problems(support, desc=desc_framework(os.path.join(handback, "kernel_src")) is not None)
        P += sp
        if not sp:
            refusals, rp = CS.load_refusals(contract)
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
    # §7.3 #2
    if lh["lhbnc"]:
        res["refusals_added"].append(lh["refusal"])
        P.append(f"{lh['refusal']['what']} ({lh['layout_source']}): {lh['refusal']['reason']}")
        if isinstance(support, dict) and lh["refusal"]["what"] not in (support.get("refusals") or []):
            P.append("support.json does not list the LHBNC refusal")
    if gpu and not P:
        res["gpu"] = gpu_check(handback, task, meta, support, work or os.path.join(os.path.dirname(handback), "handback_gpu"),
                               fallback_tol)
        P += res["gpu"]["problems"]
        res["warnings"] += res["gpu"].get("warnings") or []
        if res["gpu"].get("no_verdict"):
            res["no_verdict"] = True
    elif gpu:
        res["gpu"] = {"skipped": "CPU checks failed"}
    res["ok"] = not P
    return res


# ---------------------------------------------------------------------------
# check --gpu
# ---------------------------------------------------------------------------

def variant_manifest(man, widths, ctxs):
    """``man`` (ut_manifest.json) with its deployment cases replaced by ``widths`` x ``ctxs`` (same steps / roles as
    its first deployment case, fresh seeds above every recorded one); no compress-edge cases."""
    import ut_manifest as UM
    cases = man.get("layer_cases") or []
    tmpl = next((c for c in cases if "timing" in (c.get("roles") or [])), None) or (cases[0] if cases else None)
    if tmpl is None:
        raise ValueError("ut_manifest.json has no case to model the variant on")
    seed0 = max([int(s) for c in cases for s in c.get("seeds") or []] + [0]) + 1
    out, k = [], 0
    verify = tmpl.get("regime") == "target_verify" and int(tmpl.get("q") or 0) >= 2
    for w in widths:
        for c in ctxs:
            case = {key: v for key, v in tmpl.items() if key not in ("boundary", "residues")}
            if verify:
                # a verify case: T = reqs x q tokens, its own seeded acceptance schedule for that request count
                q, seed = int(tmpl["q"]), seed0 + k
                r = int(w) // q
                if r * q != int(w):
                    raise ValueError(f"variant width {w} is not a multiple of the verify q {q}")
                aseed = seed + UM.VERIFY_ACCEPT_SALT
                out.append(dict(case, sig=UM.verify_sig(r, q, c), width=int(w), reqs=r, ctx=int(c), seeds=[seed],
                                accept={"seed": aseed,
                                        "schedule": UM.verify_schedule(aseed, r, q - 1, int(tmpl["steps"]))}))
            else:
                out.append(dict(case, sig=UM.sig_of(w, c), width=int(w), ctx=int(c), seeds=[seed0 + k]))
            k += 1
    new = dict(man, layer_cases=out)
    if isinstance(new.get("sequence"), dict):
        new["sequence"] = dict(new["sequence"], **{"from": out[0]["sig"]})
    if isinstance(new.get("workload"), dict):
        new["workload"] = {"weighting": "uniform", "weights": {c["sig"]: round(1.0 / len(out), 6) for c in out},
                           "evidence": "handback check --gpu variant"}
    return new


# the one-line ``SPEC = {...}`` freeze_layer.render_cases writes (json.dumps of target / prefix / contexts / widths)
CASES_SPEC_RE = re.compile(r"^SPEC = (.*)$", re.M)
CASES_SPEC_KEYS = ("target", "prefix", "contexts", "widths")
NO_SPEC = "cases.py has no Freeze-rendered SPEC line"


def variant_cases(text, widths, ctxs):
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
    ver = spec.get("verify")
    if isinstance(ver, dict) and ver.get("k"):
        # a target_verify task: SPEC widths are its decode widths (none), its verify batches are verify.reqs
        q = int(ver["k"]) + 1
        want = {"contexts": want["contexts"], "widths": [],
                "verify": dict(ver, reqs=[int(w) // q for w in widths])}
    if all(spec[k] == v for k, v in want.items()):
        return text
    return text[:m.start(1)] + json.dumps(dict(spec, **want)) + text[m.end(1):]


# Variant-only harness fixes (``refresh_harness``): replay-only fixes a handback variant's new widths / contexts can
# need while the frozen task's own sigs never exercised the defect. They live under ``variant_harness/``, NOT in the
# vendored sources: task_scaffold vendors (and verify_freeze / stage_scaffold / prefix_live_sglang pin) this tree's
# base copies, which stay byte-identical to what the frozen tasks hold. ``{vendored name: sha256 of the base copy the
# fixed file was derived from}``: a variant takes the fixed file only when its copy AND this tree's base copy are
# that base (else the fix may not apply to what the variant runs). cases_sglang.py: LayerEnv._layout_ids (a DSA
# layer's replay KV in the capture's physical page order; the base copy's ascending fresh locations summed a
# recycled-page row's canonical top-k in another order: handback's width-5 fallback of GLM-5.3 dense at ctx 8192,
# ~0.5 % on row 0 only).
VARIANT_HARNESS = os.path.join(HERE, "variant_harness")
VARIANT_FIXES = {"cases_sglang.py": "9592933c6c3a8346a169df219332a7a191df00be5a58b42b600f9d7b7ef15522"}
VARIANT_REFRESH = tuple(VARIANT_FIXES)


def _vendored_sources():
    """``{name: source path in this tree}`` of every harness file ``task_scaffold`` vendors into a task."""
    import task_scaffold as TS
    out = {n: os.path.join(TS._E2E, n) for n in TS.E2E_FILES}
    for n in (TS.ALL_OWN_FILES + TS.LITE_FILES + TS.PREFIX_FILES + TS.SGLANG_PREFIX_FILES + TS.TOPK_FILES):
        out[n] = os.path.join(TS._HERE, n)
    return out


def refresh_harness(dst, names=VARIANT_REFRESH):
    """Replace ``dst``'s vendored copies of ``names`` with this tree's variant-only fixed files
    (``variant_harness/<name>``, ``VARIANT_FIXES``), but only when, for each, ``dst``'s copy and this tree's vendored
    base copy are both the base the fix was derived from, and every OTHER vendored harness file ``dst`` has is
    byte-identical to this tree's: the variant then runs exactly this tree's harness plus the fixes, never a mix.
    Otherwise ``dst`` keeps the frozen copies. A file is replaced by unlinking it first (never written through a link
    into the frozen task). Returns ``(refreshed names, note)``: note None, or why nothing was refreshed."""
    src = _vendored_sources()
    want, stale = [], []
    for n in names:
        p, fix, base = os.path.join(dst, n), os.path.join(VARIANT_HARNESS, n), VARIANT_FIXES.get(n)
        if not (os.path.isfile(p) and os.path.isfile(fix) and base):
            continue
        h = _sha(p)
        if h == _sha(fix):
            continue                                        # already the fixed copy
        if h != base:
            stale.append(f"{n} is not the base copy variant_harness/{n} was derived from")
        elif not os.path.isfile(src.get(n) or "") or _sha(src[n]) != base:
            stale.append(f"this tree's {n} is no longer the base copy variant_harness/{n} was derived from "
                         f"(re-derive the fix and VARIANT_FIXES)")
        else:
            want.append(n)
    if stale:
        return [], (f"the variant keeps the frozen task's harness: {'; '.join(stale)}, so this tree's replay fixes "
                    f"are not applied")
    if not want:
        return [], None
    other = sorted(n for n, p in src.items() if n not in names and os.path.isfile(os.path.join(dst, n))
                   and (not os.path.isfile(p) or _sha(os.path.join(dst, n)) != _sha(p)))
    if other:
        return [], (f"the variant keeps the frozen task's {', '.join(want)}: its other vendored harness files "
                    f"differ from this tree's ({', '.join(other[:6])}), so this tree's replay fixes are not applied")
    for n in want:
        os.remove(os.path.join(dst, n))
        shutil.copy2(os.path.join(VARIANT_HARNESS, n), os.path.join(dst, n))
    return want, None


def _manifest_identity(man, dst, names):
    """``man`` with ``generator.sglang.files`` re-hashed for the refreshed ``names`` it lists (prefix_live_sglang's
    identity of the vendored files, which verify_freeze checks)."""
    sg = ((man.get("generator") or {}).get("sglang")) if isinstance(man.get("generator"), dict) else None
    if not isinstance(sg, dict) or not isinstance(sg.get("files"), dict):
        return man
    files = dict(sg["files"])
    for n in names:
        if n in files:
            files[n] = _sha(os.path.join(dst, n))
    return dict(man, generator=dict(man["generator"], sglang=dict(sg, files=files)))


def build_variant(task, kernel_src, dst, widths, ctxs, tol=None, notes=None):
    """A copy of ``task`` with ``kernel_src``, meta widths / context_buckets (and tol) set, its ut_manifest
    restricted to widths x ctxs, its cases.py SPEC widths / contexts set to the same (``variant_cases``), this
    tree's replay fixes (``refresh_harness``; ``notes``, a list, gets what was refreshed or why not) and the task
    re-pinned. The copy always has its own real, empty ``cache`` dir (live references): nothing is written into the
    frozen task."""
    import task_scaffold as TS
    import ut_manifest as UM
    FG.candidate_ws(task, kernel_src, dst)
    refreshed, why = refresh_harness(dst)
    if notes is not None:
        if refreshed:
            notes.append(f"variant {os.path.basename(os.path.dirname(dst))}: harness {', '.join(refreshed)} from "
                         f"this tree's variant_harness/ (replay fixes; the frozen task's copies are unchanged)")
        if why:
            notes.append(f"variant {os.path.basename(os.path.dirname(dst))}: {why}")
    # always a real, empty cache/ (the frozen task's may be a link, a dir or absent): the variant's legs build and
    # load their live reference there (fuse_gate legs link it), never in the frozen task
    cache = os.path.join(dst, "cache")
    if os.path.islink(cache) or os.path.isfile(cache):
        os.unlink(cache)
    elif os.path.isdir(cache):
        shutil.rmtree(cache)
    os.makedirs(cache)
    meta = _json(os.path.join(dst, "meta.json"), {})
    meta.update(widths=[int(w) for w in widths], context_buckets=[int(c) for c in ctxs])
    if isinstance(meta.get("verify"), dict) and meta["verify"].get("k"):     # widths are reqs x q tokens
        q = int(meta["verify"]["k"]) + 1
        meta["verify"] = dict(meta["verify"], reqs=[int(w) // q for w in widths])
    if tol is not None:
        meta["tol"] = tol
        meta["numerics"] = dict(meta.get("numerics") or {}, layer_tol=tol)
    _write_json(os.path.join(dst, "meta.json"), meta, indent=2)
    mpath = os.path.join(dst, "ut_manifest.json")
    man = _json(mpath)
    if isinstance(man, dict):
        new = _manifest_identity(variant_manifest(man, widths, ctxs), dst, refreshed)
        bad = UM.problems(new, meta)
        if bad:
            raise ValueError(f"variant manifest: {bad[:4]}")
        os.remove(mpath)  # may be a hard copy of a pinned file; never write through
        _write_json(mpath, new, indent=2)
    cpath = os.path.join(dst, "cases.py")
    try:
        with open(cpath, encoding="utf-8", newline="") as fh:
            text = fh.read()
    except OSError as e:
        raise ValueError(f"{NO_SPEC} (no readable cases.py: {e})")
    new_text = variant_cases(text, widths, ctxs)
    if new_text != text:
        os.remove(cpath)  # never write through a link into the frozen task
        with open(cpath, "w", encoding="utf-8", newline="") as fh:
            fh.write(new_text)
    if meta.get("integrity"):
        TS.pin(dst)
    return dst


def gpu_cases(meta, support):
    """(fallback (width, ctxs), boundary (widths, ctxs)): a width just outside support.json at the smallest and the
    largest supported bucket; the extreme supported widths at the extreme supported buckets. The fallback runs both
    extreme buckets, like the boundary: a layer with its own DSA index-K cache has sequence checks only above the
    indexer's top-k (cases_sglang.sequence_cases refuses a task without such a context), and a fallback that never
    reaches the largest context would not see the native path there."""
    sw = sorted(support["widths"])
    ctxs = sorted(c for c in _ints(meta.get("context_buckets")) if c <= support["max_context"]) or [support["max_context"]]
    ext = _uniq([ctxs[0], ctxs[-1]])
    sd = support.get("spec_decode") if isinstance(support.get("spec_decode"), dict) else None
    if sd and int(sd.get("q") or 0) >= 2:
        # a target_verify task: widths are TOKEN widths reqs x q; the fallback is a request count outside the
        # supported set (its batch is still a uniform q-token verify batch, so only the request count is out of
        # support), the boundary the extreme supported request counts
        q = int(sd["q"])
        reqs = sorted(_ints(sd.get("reqs"))) or sorted({w // q for w in sw})
        out_r = next(r for r in range(1, max(reqs) + 2) if r not in reqs)
        return (out_r * q, ext), (_uniq([reqs[0] * q, reqs[-1] * q]), ext)
    out_w = next((w for w in sorted(_ints(meta.get("widths"))) if w not in sw), None) or (max(sw) + 1)
    return (out_w, ext), (_uniq([sw[0], sw[-1]]), ext)


def _runner():
    import stage_scaffold as SS
    return SS


def gpu_check(handback, task, meta, support, work, fallback_tol=FALLBACK_TOL, run=None, gate=None, flat=None):
    """§7.4 GPU part (module doc). ``run`` / ``gate`` / ``flat`` replace the unittest / fuse_gate calls / the K2 flat
    import (tests); with ``run`` replaced and no ``flat``, the flat import is skipped."""
    work = os.path.abspath(work)
    os.makedirs(work, exist_ok=True)
    ks = os.path.join(handback, "kernel_src")
    (fw, fc), (bws, bcs) = gpu_cases(meta, support)
    out = {"problems": [], "warnings": [], "work": work,
           "fallback": {"width": fw, "ctx": fc[0], "ctxs": list(fc), "tol": fallback_tol},
           "boundary": {"widths": bws, "ctxs": bcs}}
    try:
        notes = []
        fdir = build_variant(task, ks, os.path.join(work, "fallback", "task"), [fw], list(fc), tol=fallback_tol,
                             notes=notes)
        bdir = build_variant(task, ks, os.path.join(work, "boundary", "task"), bws, bcs, notes=notes)
        out["warnings"] += notes
    except (ValueError, SystemExit, OSError) as e:
        out["problems"].append(f"gpu: could not build the variant tasks: {e}")
        return out
    if run is None:
        SS = _runner()
        try:
            lock, env = SS._lock_cmd(task)
        except SystemExit as e:
            out["problems"].append(f"gpu: no GPU lock: {e}")
            return out

        def run(d, log):
            return SS._run(d, lock, env, ["--correctness"], log)
        if flat is None:
            def flat():
                return flat_import(handback, meta["candidate_bind"], meta["layer_kind"], stubs=False)
    if flat is not None:
        # K2: the flat import again in this (the GPU container's) env, nothing stubbed: every module must import
        fl = flat()
        out["flat_import"] = fl.get("record")
        out["problems"] += fl.get("problems") or []
        out["warnings"] += fl.get("warnings") or []
    r = run(fdir, os.path.join(work, "fallback.log"))
    out["fallback"].update({k: r.get(k) for k in ("correctness", "incomplete", "log", "no_verdict")})
    if r.get("no_verdict"):
        out["no_verdict"] = True
        out["problems"].append(f"no_verdict: gpu fallback: {r.get('incomplete')} (log {r.get('log')})")
    elif r.get("correctness") != "PASS":
        out["problems"].append(f"gpu fallback: width {fw} (outside support.json) is not native byte for byte at tol "
                               f"{fallback_tol}: {r.get('correctness') or r.get('incomplete')} (log {r.get('log')})")
    if gate is None:
        def gate(d, gout):
            p = subprocess.run([sys.executable, os.path.join(HERE, "fuse_gate.py"), "check", "--task", d,
                                "--kernel-src", ks, "--phase", "optimize", "--quick", "--out", gout],
                               capture_output=True, text=True)
            g = _json(gout)
            return g if isinstance(g, dict) else {"ok": False, "problems": [f"fuse_gate exit {p.returncode}: "
                                                                            f"{(p.stdout + p.stderr)[-600:]}"]}
    g = gate(bdir, os.path.join(work, "boundary", "gate.json"))
    out["boundary"].update(ok=g.get("ok"), launches_per_layer=g.get("launches_per_layer"),
                           problems=g.get("problems"), gate=os.path.join(work, "boundary", "gate.json"))
    # information only (the verdict below is unchanged): the hollow / census legs as the gate recorded them, and a
    # hollow leg that gave no verdict (the gate counts it as not PASS; its failure is otherwise invisible here)
    checks = g.get("checks") if isinstance(g.get("checks"), dict) else {}
    for leg in ("hollow", "census"):
        if isinstance(checks.get(leg), dict):
            row = dict(checks[leg])
            if isinstance(row.get("incomplete"), str):
                row["incomplete"] = row["incomplete"][-800:]
            out["boundary"][leg] = row
    if g.get("warnings"):
        out["boundary"]["warnings"] = g.get("warnings")
    hol = out["boundary"].get("hollow") or {}
    if hol and hol.get("correctness") not in ("PASS", "FAIL"):
        out["warnings"].append(f"gpu boundary: the hollow leg gave no verdict (exit {hol.get('exit')}): "
                               f"{(hol.get('incomplete') or '')[-300:]} (log {hol.get('log')})")

    def first3(ps):
        ps = list(ps or [])
        return f"{ps[:3]}" + (f" (+{len(ps) - 3} more, {len(ps)} in all: gpu.boundary.problems)" if len(ps) > 3 else "")
    nv = [p for p in g.get("problems") or [] if str(p).startswith("no_verdict:")]
    if not g.get("ok") and (g.get("no_verdict") or nv):
        out["no_verdict"] = True
        out["problems"].append(f"no_verdict: gpu boundary: {first3(nv or g.get('problems') or ['no verdict'])}")
    elif not g.get("ok"):
        out["problems"].append(f"gpu boundary: the MonoKernel did not run (or failed) at widths {bws} x contexts {bcs}: "
                               f"{first3(g.get('problems'))}")
    elif g.get("launches_per_layer") != 1:
        out["problems"].append(f"gpu boundary: {g.get('launches_per_layer')} launches per layer at the support boundary "
                               "(the MonoKernel launches one)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--task", required=True, help="the frozen layer task (walkback installed into its kernel_src/)")
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--accept", required=True, help="the fuse_gate.py walkback --out dir (walkback.json)")
    p.add_argument("--out", required=True, help="<eval_dir>/deliverables/<short_name>/handback")
    p.add_argument("--contract", default="", help="the Contract dir (default <eval_dir>/contracts/<kind>)")
    c = sub.add_parser("check")
    c.add_argument("--handback", required=True)
    c.add_argument("--task", required=True)
    c.add_argument("--gpu", action="store_true", help="also the fallback / boundary runs (GPU, under the task's lock)")
    c.add_argument("--work", default="", help="--gpu scratch (default <handback>/../handback_gpu)")
    c.add_argument("--fallback-tol", type=float, default=FALLBACK_TOL)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pack":
            r = pack(a.task, a.eval_dir, a.accept, a.out, a.contract or None)
        else:
            r = check(a.handback, a.task, gpu=a.gpu, work=a.work or None, fallback_tol=a.fallback_tol)
    except SystemExit as e:
        if isinstance(e.code, int):
            raise
        r = {"ok": False, "problems": [str(e)], "refusals_added": []} if a.cmd == "check" else \
            {"ok": False, "problems": [str(e)]}
    print(json.dumps(r, default=str))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
