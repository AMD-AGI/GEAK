#!/usr/bin/env python3
"""Give a kernel_src built before V3 the runtime guard -- on a COPY (the source is never written).

  guard_retrofit.py --kernel-src SRC --task OLD_TASK [--contract OLD_CONTRACT] --out DST [--patch P.diff] [--force]
                    [--weight-path PATH ...] [--refresh-only FILE ...]

1. copies SRC to DST (no __pycache__ / *.pyc);
2. vendors the shared runtime's missing modules into DST/mk_runtime (stage_templates.vendor_runtime: adds guard.py)
   and (W5) REFRESHES every vendored DST/mk_runtime/*.py the shared runtime has with the shared copy (stage_gate's
   shape check wants them byte-identical; a guard.py / host.py fix reaches an old kernel only this way);
   ``runtime_refreshed`` lists the files overwritten. SRC is never written. A refreshed file other than the host-side
   ``guard.py`` / ``host.py`` (``allreduce.py``, ``abi.py``, ... after a shared-runtime change) changes what the
   kernel compiles -- its device code / numerics are no longer the ones it was gated with: those are also listed in
   ``runtime_refreshed_device`` (only when non-empty) and DST must be re-gated (fuse_gate) before use;
   ``--refresh-only FILE`` (repeatable, e.g. ``guard.py --refresh-only host.py``) limits the refresh to those
   files (the others keep SRC's copy; the gate's shape check then reports the difference);
3. writes DST/mk_guard.json = fuse_gate.guard_doc(OLD_TASK, OLD_CONTRACT): the stamp is the framework the kernel was
   frozen, built and checked on (OLD_TASK meta.framework) and the tensor specs what it assumes (the OLD Contract's
   decode_attention deploy strides / kv_write.layout, else OLD_TASK facts/kv.json) and (U5) ``weights``: every
   weight / buffer path the kernel reads (the OLD Contract stages' ``weights`` + SRC's own ``*_PATH`` constants +
   each ``--weight-path``: a path the old adapter reads only in code, e.g. a ``getattr`` with a fallback) with the
   dtype / shape / strides of OLD_TASK ``layer_weights/rank*.json`` (what the kernel was built for); W5: plus every
   path fuse_gate.weights_scan finds the adapter / kernel_src reading in code (after the patch) that resolves in
   that index and is not declared yet (source ``scan <file>:<line>``; ``weights_scan`` in the output: the scan,
   the paths added, the dynamic reads it could not resolve); DST/mk_kv_layout.json stays SRC's. 2026-12-09:
   ``backends`` (the weight modules' MoE / linear backends) from OLD_TASK ``layer_weights/rank*.json`` ``backends``
   or ``--backends FILE`` (``mk_runtime.guard.layer_backends`` of the layer built under OLD_TASK's freeze regime), and
   a state cache's ``span`` from OLD_TASK ``facts/kv.json`` ``state_layout`` or ``--state-layout FILE`` (``{cache
   path: mk_runtime.guard.state_layout(views)}``); a task without either gets neither (not checked, as before);
   a handback copy (DST named kernel_src, ``support.json`` next to it) gets ``kv_layout.runtime_check`` rewritten to
   the new tensors (``support_updated``; the guard compares the two). ``--task`` repeated (a D2 kernel: decode + MTP
   verify): the first task's doc + a ``variants`` entry per other task (fuse_gate.variants_doc), each with its own
   tensors / span (``--state-layout`` / ``--backends`` once for every task or once per ``--task``);
4. applies P (a unified diff against the kernel_src dir, ``a/mk_adapter.py`` / ``b/mk_adapter.py``: the adapter's
   ``from mk_runtime import guard`` + the one ``guard.admit(self, _KS, ..., init=..., group=...)`` line + its
   ``_mk_kv*`` method + the kernel-path call wrapped in ``guard.call``; ``init=`` hands the adapter's lazy state
   builder to the guard, ``group=`` the TP cpu group (a collective decision), ``guard.call`` the first launch, U5) with
   ``patch -p1``; a patch that does not apply cleanly fails the run (DST is removed).

Prints one JSON line: ``{ok, out, source, source_sha, tree_sha, runtime_added, runtime_refreshed,
[runtime_refreshed_device], [source_changed_device], guard_file, patched, weights_scan, [weights_scan_error], guard,
problems}``
(``guard`` = fuse_gate.guard_record of DST: the admit calls found, spec problems). Exit 0 on ok.

``--desc <framework>/<family>`` (W1, ``mk.desc/1``; docs/desc.md): the copy becomes a desc kernel built per layout.
Steps 1 and 4 as above; instead of 2 / 3:

2'. every ``DST/mk_runtime/*.py`` is REFRESHED from the shared runtime (overwritten; a file the shared runtime no
    longer has is removed): the gate's shape check wants them byte-equal, and the desc guard / ``desc.py`` are new;
3'. ``DST/mk_desc.json`` (desc_shims.desc_spec: the decode_attention parameter block of SRC's template module ->
    build_params / supports / defaults; entry ``mk_<kind>``), the shim vendored to
    ``DST/mk_shims/<framework>/<family>.py`` and ``DST/mk_guard.json`` = the guard_doc above + ``desc`` + ``numerics``
    ``{"ar_round": <the build's>}`` (desc_shims.ar_numerics: OLD_CONTRACT allreduce.round, SRC's ``AR_ROUND`` /
    ``rounding=`` literals; must agree) with the build-param table row strides freed (``stride[0] = null``).

A shim with a cache table instead of a decode_attention ``LAYOUT`` (``CACHES`` / ``TENSOR_KEYS``: DSv4 csa_moe):
3'' the Contract stages' ``allreduce.round`` (one value) is written into the kernel's all-reduce rounding constants
    (desc_shims.set_ar_round: the entry's ``AR_ROUND``, a module's non-empty ``AR_ROUND`` with ``AR = True``, a
    ``rounding=NAME`` literal passed to an all-reduce call; a round outside ``rne`` / ``trunc`` is refused;
    ``desc_info.ar_round_set`` lists the rewrites and, when there is any, the top-level ``source_changed_device``
    ``["<module>.<CONST>: <old>-><new>", ...]`` marks DST's device code as different from the gated build's, like
    ``runtime_refreshed_device``: a rebuild with the Contract's numerics, re-gate it before use), then
    ``DST/mk_desc.json`` = desc_shims.caches_spec (no build parameters: page strides are
    run-time arguments; supports = the build's cache formats / geometry / index element sizes), the shim vendored and
    mk_guard.json + ``desc`` / ``numerics``.

The patch then makes the adapter describe the layer (``shim.describe``), hand the descriptor to
``guard.admit(..., desc=)`` and build through ``desc.variant`` (one module instance + kernel name per layout).
Without ``--desc`` nothing of this happens (the V3 / U5 retrofit, unchanged).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import desc_shims as DS  # noqa: E402
import fuse_gate as FG  # noqa: E402
import stage_scaffold as SS  # noqa: E402
import stage_templates as ST  # noqa: E402


HOST_SIDE = ("guard.py", "host.py")    # refreshed runtime files that change no device code


def refresh_runtime(ks, only=None):
    """W5: overwrite every ``ks/mk_runtime/*.py`` the shared runtime also has and that differs from it (the gate's
    shape check requires byte equality); files the shared runtime lacks are left alone; ``only`` (file names): just
    those. Returns the paths written, relative to ``ks``."""
    rt, out = os.path.join(ks, "mk_runtime"), []
    if not os.path.isdir(rt):
        return out
    for f in sorted(os.listdir(rt)):
        shared = os.path.join(ST.RUNTIME_DIR, f)
        mine = os.path.join(rt, f)
        if not (f.endswith(".py") and os.path.isfile(shared) and os.path.isfile(mine)):
            continue
        if only is not None and f not in only:
            continue
        with open(shared, "rb") as a, open(mine, "rb") as b:
            if a.read() == b.read():
                continue
        shutil.copy2(shared, mine)
        out.append(os.path.relpath(mine, ks))
    return out


def remove_stale_runtime(ks):
    """W1 (--desc): remove the vendored ``ks/mk_runtime/*.py`` the shared runtime no longer has, so the copy's runtime
    equals the shared one file for file. Returns the removed paths (``-mk_runtime/<f>``)."""
    rt, out = os.path.join(ks, "mk_runtime"), []
    if not os.path.isdir(rt):
        return out
    want = {f for f in os.listdir(ST.RUNTIME_DIR) if f.endswith(".py")}
    for f in sorted(os.listdir(rt)):
        if f.endswith(".py") and f not in want:
            os.remove(os.path.join(rt, f))
            out.append(f"-mk_runtime/{f}")
    return out


def _desc_files(src, task, out, contract, desc, doc):
    """--desc: mk_desc.json + the vendored shim + mk_guard.json's desc additions. Returns (doc, info, problems)."""
    fw, _, family = str(desc).partition("/")
    if not fw or not family or not os.path.isfile(DS.shim_path(fw, family)):
        return doc, {}, [f"--desc {desc}: no shim {DS.shim_path(fw, family)} (layer/shims/<framework>/<family>.py)"]
    meta, kind, _ = FG._layer(task)
    decl = DS.declared(DS.shim_path(fw, family))
    probs = []
    if (doc.get("framework") or {}).get("name") != fw:
        probs.append(f"--desc {desc}: the task's framework is {(doc.get('framework') or {}).get('name')!r}")
    target = (meta.get("candidate_bind") or {}).get("target")
    if decl.get("TARGET") != target or decl.get("KIND") != kind:
        probs.append(f"--desc {desc}: the shim is for {decl.get('TARGET')} ({decl.get('KIND')}), the task binds "
                     f"{target} ({kind})")
    if probs:
        return doc, {}, probs
    entry = f"mk_{kind}"
    if (decl.get("LAYOUT") or {}).get("template") != "decode_attention" and decl.get("CACHES"):
        return _caches_desc_files(out, contract, fw, family, entry, decl, meta, doc)
    spec, sp = DS.write_desc(out, fw, family, entry, decl, tp_world=meta.get("tp"))
    probs += sp
    if spec is None:
        return doc, {}, probs
    num, nsrc, np_ = DS.ar_numerics(out, contract, entry)
    probs += np_
    doc = DS.desc_guard(doc, spec, num)
    info = {"desc_file": os.path.join(out, DS.DESC_FILE), "shim": spec["shim"], "build_params": spec["build_params"],
            "defaults": spec["defaults"], "numerics": num, "numerics_sources": nsrc,
            "build_param_dims": doc["desc"]["build_param_dims"], "shim_versions": decl.get("VERSIONS")}
    return doc, info, probs


def _caches_desc_files(out, contract, fw, family, entry, decl, meta, doc):
    """--desc for a shim with a cache table (``CACHES``, no decode_attention ``LAYOUT``; DSv4 csa_moe): the
    Contract's ``allreduce.round`` becomes the kernel's one all-reduce rounding constant (``desc_shims.set_ar_round``,
    then ``ar_numerics`` must agree), ``mk_desc.json`` = ``desc_shims.caches_spec`` (no build parameters), the shim
    vendored, mk_guard.json + desc / numerics. Returns (doc, info, problems)."""
    r, changes, probs = DS.set_ar_round(out, contract, entry)
    if probs:
        return doc, {}, probs
    num, nsrc, np_ = DS.ar_numerics(out, contract, entry)
    if np_ or not num:
        return doc, {}, np_ or ["the build's all-reduce rounding is undetermined"]
    off = [f"{m}.{c} = {v!r}" for m, c, v in DS.ar_sites(out, entry) if v != num["ar_round"]]
    if off:     # set_ar_round wrote every site: anything else is a bug, never a desc kernel
        return doc, {}, [f"all-reduce rounding constants still differ from {num['ar_round']!r} after "
                         f"set_ar_round: {off}"]
    rec = {"ar_round": num["ar_round"], "constants": [f"{m}.{c}" for m, c, _ in DS.ar_sites(out, entry)],
           "from": "the Contract stages' allreduce.round (guard_retrofit --desc: desc_shims.set_ar_round)"}
    spec, sp = DS.write_caches_desc(out, fw, family, entry, decl, doc, tp_world=meta.get("tp"),
                                    widths=meta.get("widths"), numerics=rec)
    if spec is None:
        return doc, {}, sp
    doc = DS.desc_guard(doc, spec, num)
    info = {"desc_file": os.path.join(out, DS.DESC_FILE), "shim": spec["shim"], "build_params": spec["build_params"],
            "defaults": spec["defaults"], "supports": spec["supports"], "numerics": num, "numerics_sources": nsrc,
            "ar_round_set": changes, "build_param_dims": doc["desc"]["build_param_dims"],
            "shim_versions": decl.get("VERSIONS")}
    return doc, info, []


def _json_arg(path, flag):
    """The JSON object of a ``--backends`` / ``--state-layout`` file (None without one)."""
    if not path:
        return None
    try:
        with open(path) as fh:
            d = json.load(fh)
    except (OSError, ValueError) as e:
        raise ValueError(f"{flag} {path}: unreadable ({e})") from e
    if not isinstance(d, dict):
        raise ValueError(f"{flag} {path}: not a JSON object")
    return d


def sync_support(out, doc):
    """A handback copy (``out`` named kernel_src with a ``support.json`` next to it, which mk_runtime.guard.load_spec
    reads): its ``kv_layout.runtime_check`` rewritten to the new mk_guard.json tensors (handback.kv_layout_of's rule)
    so the guard does not refuse the retrofit on a stale copy. Returns the path written, or None."""
    if os.path.basename(out) != "kernel_src":
        return None
    path = os.path.join(os.path.dirname(out), "support.json")
    sup = FG._json(path) if os.path.isfile(path) else None
    kvl = sup.get("kv_layout") if isinstance(sup, dict) else None
    if not isinstance(kvl, dict) or "runtime_check" not in kvl:
        return None
    want = doc.get("tensors") or None
    if kvl["runtime_check"] == want:
        return None
    kvl["runtime_check"] = want
    SS._write_json(path, sup)
    return path


def _variant_args(arg, n, flag):
    """``--backends`` / ``--state-layout`` paths: none, one (every task) or one per ``--task``."""
    arg = [arg] if isinstance(arg, str) else list(arg or [])
    if not arg:
        return [None] * n
    if len(arg) == 1:
        return arg * n
    if len(arg) == n:
        return arg
    raise ValueError(f"give {flag} once (every task) or once per --task ({n})")


def retrofit(kernel_src, task, out, contract=None, patch=None, force=False, weight_paths=None, refresh_only=None,
             desc=None, backends=None, state_layouts=None):
    tasks = [os.path.abspath(t) for t in ([task] if isinstance(task, str) else list(task))]
    task = tasks[0]
    src, out = (os.path.abspath(p) for p in (kernel_src, out))
    res = {"ok": False, "out": out, "source": src, "task": task, "contract": os.path.abspath(contract) if contract else None,
           "patch": os.path.abspath(patch) if patch else None, "problems": []}
    if desc:
        res["desc"] = desc
    if not os.path.isdir(src):
        res["problems"].append(f"{src} is not a directory")
        return res
    if out == src or out.startswith(src + os.sep) or src.startswith(out + os.sep):
        res["problems"].append("--out must be outside --kernel-src (the source is never written)")
        return res
    if os.path.exists(out):
        if not force:
            res["problems"].append(f"{out} exists (pass --force to rebuild it)")
            return res
        shutil.rmtree(out)
    res["source_sha"] = FG.tree_sha(src)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    res["runtime_added"] = [os.path.relpath(p, out) for p in ST.vendor_runtime(out)]
    if desc and refresh_only:
        res["problems"].append("--desc refreshes the whole vendored runtime: --refresh-only does not apply")
        shutil.rmtree(out, ignore_errors=True)
        return res
    res["runtime_refreshed"] = refresh_runtime(out, set(refresh_only) if refresh_only else None)
    if desc:     # W1: a desc kernel's runtime equals the shared one file for file (desc.py added above)
        res["runtime_removed"] = remove_stale_runtime(out)
    device = [f for f in res["runtime_refreshed"] if os.path.basename(f) not in HOST_SIDE]
    if device:
        res["runtime_refreshed_device"] = device     # the kernel compiles different code now: re-gate DST
    res["patched"] = False
    if patch:
        p = subprocess.run(["patch", "-p1", "--forward", "--no-backup-if-mismatch", "-r", "-", "-d", out, "-i",
                            os.path.abspath(patch)], capture_output=True, text=True)
        res["patch_output"] = (p.stdout + p.stderr).strip()[-2000:]
        if p.returncode != 0:
            res["problems"].append(f"patch {patch} does not apply (exit {p.returncode})")
            shutil.rmtree(out, ignore_errors=True)
            return res
        res["patched"] = True
    meta = FG._json(os.path.join(task, "meta.json"), {}) or {}
    bind = dict(meta.get("candidate_bind") or {"file": "kernel_src/mk_adapter.py"})
    try:
        bks = [_json_arg(b, "--backends") for b in _variant_args(backends, len(tasks), "--backends")]
        sls = [_json_arg(x, "--state-layout") for x in _variant_args(state_layouts, len(tasks), "--state-layout")]
        bk, sl = bks[0], sls[0]
        if len(tasks) > 1 and desc:
            raise ValueError("--desc with several --task (variants) is not supported")
    except ValueError as e:
        res["problems"].append(str(e))
        shutil.rmtree(out, ignore_errors=True)
        return res
    doc = FG.guard_doc(task, contract, src, weight_paths, backends=bk, state_layouts=sl)
    # W5: the paths the (patched) adapter / kernel_src read in code that the task's index knows, not declared yet
    adapter = os.path.join(out, os.path.basename(bind.get("file") or "mk_adapter.py"))
    try:
        scan = FG.weights_scan(task, out, adapter, bind.get("impl_attr"),
                               [w.get("path") for w in doc.get("weights") or []] if "weights" in doc else None)
    except Exception as e:  # noqa: BLE001 -- the scan is an aid: a scanner failure is reported, the retrofit goes on
        scan, res["weights_scan_error"] = None, f"{type(e).__name__}: {e}"
    added = [(m["path"], "scan " + ", ".join(m["sites"][:4])) for m in (scan or {}).get("missing") or []]
    if added:
        doc = FG.guard_doc(task, contract, src, list(weight_paths or []) + added, backends=bk, state_layouts=sl)
    if scan is not None:
        res["weights_scan"] = {"scan": len(scan["scan"]), "added": [a[0] for a in added], "dynamic": scan["dynamic"],
                               "skipped_empty": scan.get("skipped_empty") or []}
        if scan.get("scan_errors"):
            res["weights_scan"]["errors"] = scan["scan_errors"]
    if doc.get("span_problems"):
        res["problems"] += doc["span_problems"]
    if len(tasks) > 1:
        # D2: one kernel_src for several deployments (decode + MTP verify): each task's own tensors / span as a
        # variant (fuse_gate.variants_doc, the guard-variants rule); the weights the first task's scan added apply
        # to every task
        wp = list(weight_paths or []) + added
        docs = [doc] + [FG.guard_doc(t, contract, src, wp, backends=b, state_layouts=x)
                        for t, b, x in zip(tasks[1:], bks[1:], sls[1:])]
        res["problems"] += [f"{t}: {x}" for t, d in zip(tasks[1:], docs[1:]) for x in d.get("span_problems") or []]
        vdoc, vp = FG.variants_doc(tasks, docs)
        if vp:
            res["problems"] += vp
            shutil.rmtree(out, ignore_errors=True)
            return res
        doc = vdoc
        res["variants"] = [doc["name"]] + [v["name"] for v in doc["variants"]]
    if doc.get("backends_unidentified"):
        res["backend_warnings"] = FG.backend_warnings(len(doc.get("backends") or {}), doc["backends_unidentified"])
    elif "backends" not in doc:
        res["backend_warnings"] = FG.backend_warnings(None, None)
    doc["generated_by"] = "guard_retrofit"
    doc["retrofit_of"] = src
    if desc:     # W1: mk_desc.json + the vendored shim + mk_guard.json's desc / numerics / build-parameter dims
        doc, res["desc_info"], dp = _desc_files(src, task, out, contract, desc, doc)
        if dp:
            res["problems"] += dp
            shutil.rmtree(out, ignore_errors=True)
            return res
        changed = [f"{c['module']}.{c['const']}: {c['old']}->{c['new']}"
                   for c in res["desc_info"].get("ar_round_set") or []]
        if changed:     # the kernel's device numerics are now the Contract's, not the gated build's: re-gate DST
            res["source_changed_device"] = changed
    path = os.path.join(out, FG.GUARD_FILE)
    SS._write_json(path, doc)
    res["guard_file"] = path
    sup = sync_support(out, doc)
    if sup:
        res["support_updated"] = sup     # kv_layout.runtime_check = the new tensors (load_spec compares them)
    res["weights"] = len(doc.get("weights") or []) if "weights" in doc else None
    res["weights_unresolved"] = doc.get("weights_unresolved") or []
    # guard_record wants a workspace (ws/kernel_src): DST's parent stands in when DST is named kernel_src
    ws = os.path.dirname(out) if os.path.basename(out) == "kernel_src" else None
    if ws:
        res["guard"], res["guard_warnings"] = FG.guard_record(ws, bind)
    res["tree_sha"] = FG.tree_sha(out)
    res["source_sha_after"] = FG.tree_sha(src)
    if res["source_sha_after"] != res["source_sha"]:
        res["problems"].append("the source kernel_src changed during the retrofit")
    res["ok"] = not res["problems"]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel-src", required=True)
    ap.add_argument("--task", required=True, action="append",
                    help="the layer task the kernel was built for (meta.json, facts/kv.json); repeat for a D2 kernel "
                         "(decode + MTP verify): the first is the top-level layout, the others become variants")
    ap.add_argument("--contract", help="that task's Contract dir (stages.json)")
    ap.add_argument("--out", required=True, help="the copy to write (name it kernel_src to get the guard record)")
    ap.add_argument("--patch", help="the adapter patch (unified diff, -p1 against the kernel_src dir)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--weight-path", action="append", default=[], metavar="PATH",
                    help="a weight / buffer path the old adapter reads in code (e.g. self_attn.attn.k_scale); "
                         "declared in mk_guard.json weights like the Contract's (repeatable)")
    ap.add_argument("--refresh-only", action="append", default=[], metavar="FILE",
                    help="refresh only these vendored mk_runtime files (e.g. guard.py, host.py; repeatable); "
                         "default: every differing one")
    ap.add_argument("--desc", metavar="FRAMEWORK/FAMILY",
                    help="make the copy a desc kernel (mk.desc/1): refresh mk_runtime/, write mk_desc.json, vendor "
                         "the shim layer/shims/<framework>/<family>.py, add desc / numerics to mk_guard.json")
    ap.add_argument("--backends", metavar="JSON", action="append", default=[],
                    help="mk_runtime.guard.backend_record of the layer built under the task's freeze regime "
                         "(meta.regime.env), for a task whose layer_weights index predates backends; once (every "
                         "--task) or once per --task")
    ap.add_argument("--state-layout", metavar="JSON", action="append", default=[],
                    help="{cache path: [{dtype, shape, offset, bytes}]} = mk_runtime.guard.state_layout of the frozen "
                         "layer's per-state views, for a task whose facts/kv.json predates state_layout; once (every "
                         "--task) or once per --task (an MTP verify page differs from the decode one)")
    a = ap.parse_args(argv)
    r = retrofit(a.kernel_src, a.task, a.out, a.contract, a.patch, a.force, a.weight_path, a.refresh_only or None,
                 a.desc, a.backends or None, a.state_layout or None)
    print(json.dumps(r, default=str))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
