#!/usr/bin/env python3
"""Decode level of fw_probe (fw_port A, DESIGN.md §0 "decode probe" / §1.2): run the truncated (prefix) model through
the engine for one capture (Freeze steps ``scaffold`` + ``capture``, plus ``generate`` when the capture wrote no layer
facts, i.e. UT-lite prefix tasks, on a SCRATCH copy of a task, under the GPU lock, like the Freeze itself), then compose ``probe.json["decode"]`` from what the capture recorded. Run it INSIDE the image.

    fw_probe_decode.py --task T [--out T/probe/probe.json] [--scratch DIR] [--keep] [--compose-only DIR]

- ``T`` needs ``freeze_spec.json`` (``freeze_layer.py init`` done); T itself is never written except ``--out``
  (default ``T/probe/probe.json``; merged into an existing static probe.json). The scratch task lives at
  ``<eval>/probe/layers/<task name>`` (``--scratch``: another eval dir); its eval dir is ``<eval>/probe``.
- Composition (from the scratch task): ``layer`` (class, call names, arg / out shapes + dtypes, arg roles, boundaries,
  SGLang stream in/out = the owed all-reduce protocol), ``kv`` (facts/kv.json caches without values; SGLang extra:
  buffer shapes, page size, dtype, ``req_to_token`` row stride when recorded), ``steps`` (count, widths, buckets,
  seq_lens of the first step), ``framework`` (facts/framework.json: IR priority / layer flags), ``weights`` (param /
  buffer / attr / deep paths with shapes and dtypes from layer_weights/rank*.json), ``tp`` (world size = ranks
  recorded), ``capture`` (capture_result.json minus paths), ``ok`` / ``error`` (+ the failing step's detail and the
  tail of its log when the capture fails: evidence for framework_port, never a crash).
- ``extra`` (probe-only, not in any Freeze output): the scratch capture runs with ``MK_FW_PROBE_DUMP=<scratch>/probe``,
  so each rank's capture writes ``decode_extra.rank<r>.json`` (``ut_contract.dump_decode_extra`` through the shim:
  forward signature, the first decode call's binding with shapes / strides / dtypes, vLLM attn_metadata classes and
  field names per KV layer + KV cache strides, SGLang ForwardBatch fields / forward mode / req_to_token / K-V buffer
  strides / residual stream type, TP group); merged here as ``{"rank<r>": record}`` (``{}`` when none was written,
  e.g. the reference came from a cache).
- ``--keep``: keep the scratch task (default: delete its cache/ and reference tensors after composing; the pruned
  checkpoint cache is shared and kept).
- ``--compose-only DIR``: compose from an existing task dir (no GPU), e.g. a frozen task.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "mk.probe/1"
STEPS = ("scaffold", "capture")
# A task whose capture leaves no layer facts (UT-lite prefix: facts/layer.json and layer_weights come from the live
# reference) also runs this step; decided by what the capture wrote, not by the task's mode.
FACTS_STEP = "generate"
PROBE_DUMP_ENV = "MK_FW_PROBE_DUMP"          # ut_contract.PROBE_DUMP_ENV


def _load(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _tensor_meta(v):
    """A layer_weights entry -> {shape, dtype, stride} when it carries them (lists / dicts of different trees)."""
    if isinstance(v, dict):
        return {k: v[k] for k in ("shape", "dtype", "stride") if k in v}
    if isinstance(v, list) and v and isinstance(v[0], (list, int)):
        return {"shape": v[0] if isinstance(v[0], list) else v, "dtype": v[1] if len(v) > 1 else None}
    return {}


def read_extras(probe_dir):
    """``{"rank<r>": decode_extra.rank<r>.json}`` of a probe dump dir (``ut_contract.read_decode_extras``)."""
    out = {}
    try:
        names = sorted(os.listdir(probe_dir))
    except OSError:
        return out
    for n in names:
        if n.startswith("decode_extra.") and n.endswith(".json"):
            rec = _load(os.path.join(probe_dir, n))
            if rec is not None:
                out[n[len("decode_extra."):-5]] = rec
    return out


def compose(task):
    """The ``decode`` section from a captured task dir (no GPU)."""
    f = lambda rel: _load(os.path.join(task, rel))   # noqa: E731
    lay = f("facts/layer.json") or {}
    kv = f("facts/kv.json") or {}
    steps = f("facts/steps.json") or {}
    fwf = f("facts/framework.json") or {}
    sgl = f("facts/sglang_capture.json")
    summ = f("facts/capture_summary.json") or {}
    out = {"layer": {k: lay.get(k) for k in ("layer", "layer_index", "call_names", "arg_roles", "boundaries", "args",
                                                 "kwargs", "out", "stream_in", "stream_out") if k in lay},
           "kv": {"multi_cache": kv.get("multi_cache"),
                  "caches": [{k: v for k, v in c.items() if k not in ("value_profile", "spec")}
                             for c in kv.get("caches") or []],
                  "summary": {k: summ.get(k) for k in ("kv_caches", "kv_geometry", "kv_cache_shape", "kv_block_dim",
                                                         "block_size", "block_table_stride") if k in summ}},
           "framework": fwf, "steps": {}, "weights": {}, "tp": {}}
    if sgl:
        out["kv"]["sglang"] = sgl.get("extra")
        out["layer"]["stream_in"] = sgl.get("stream_in")
        out["layer"]["stream_out"] = sgl.get("stream_out")
    st = steps.get("steps") or []
    out["steps"] = {"n": steps.get("n_steps", len(st)), "widths": sorted({s.get("width") for s in st} - {None}),
                    "buckets": sorted({s.get("bucket") for s in st} - {None}),
                    "first": {k: st[0].get(k) for k in ("seq_lens", "width", "bucket") if k in st[0]} if st else {}}
    ranks = sorted(x for x in os.listdir(os.path.join(task, "layer_weights"))
                   if x.startswith("rank") and x.endswith(".json")) if os.path.isdir(
        os.path.join(task, "layer_weights")) else []
    out["tp"] = {"ranks_recorded": len(ranks)}
    if ranks:
        w = f(os.path.join("layer_weights", ranks[0])) or {}
        out["weights"] = {"layer_class": w.get("layer_class"),
                          **{sec: {k: _tensor_meta(v) for k, v in (w.get(sec) or {}).items()}
                             for sec in ("params", "buffers", "attrs", "deep", "aliases", "tensor_attrs")
                             if isinstance(w.get(sec), dict)}}
    cr = None
    for dp, _dn, fns in os.walk(os.path.join(os.path.dirname(os.path.dirname(task)), "capture")):
        if "capture_result.json" in fns:
            cr = _load(os.path.join(dp, "capture_result.json"))
            break
    if isinstance(cr, dict):
        out["capture"] = {k: v for k, v in cr.items() if k not in ("task", "model_dir", "serve_cmd")}
        if cr.get("serve_cmd"):
            out["capture"]["serve_flags"] = [a for a in cr["serve_cmd"] if str(a).startswith("-")]
    out["extra"] = read_extras(os.path.join(task, "probe"))
    out["ok"] = bool(lay) and bool(ranks)
    if not out["ok"]:
        out["error"] = "no facts/layer.json or layer_weights in the captured task"
    return out


def scratch_dir(task, scratch=None):
    name = os.path.basename(os.path.abspath(task).rstrip("/"))
    ev = os.path.abspath(scratch) if scratch else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(task))),
                                                               "probe")
    return os.path.join(ev, "layers", name)


def has_layer_facts(task):
    """facts/layer.json and at least one layer_weights/rank<r>.json (what compose needs)."""
    lw = os.path.join(task, "layer_weights")
    return os.path.isfile(os.path.join(task, "facts", "layer.json")) and os.path.isdir(lw) and any(
        n.startswith("rank") and n.endswith(".json") for n in os.listdir(lw))


def _run_steps(scratch, steps, log, mode, timeout):
    cmd = [sys.executable, os.path.join(HERE, "freeze_layer.py"), "run", "--task", scratch]
    for s in steps:
        cmd += ["--only", s]
    env = dict(os.environ, **{PROBE_DUMP_ENV: os.path.join(scratch, "probe")})
    with open(log, mode) as fh:
        try:
            r = subprocess.run(cmd, cwd=scratch, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout,
                               start_new_session=True, env=env)
            return r.returncode
        except subprocess.TimeoutExpired:
            return -9


def run_capture(task, scratch, timeout=10800):
    """Freeze scaffold + capture of a scratch copy of ``task`` (same freeze_spec, same env), plus ``generate`` when the
    capture wrote no layer facts (UT-lite prefix). (ok, detail, log path)."""
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    os.makedirs(scratch)
    shutil.copy2(os.path.join(task, "freeze_spec.json"), os.path.join(scratch, "freeze_spec.json"))
    log = scratch + ".probe.log"
    steps = list(STEPS)
    rc = _run_steps(scratch, steps, log, "w", timeout)
    status = _load(os.path.join(scratch, "freeze_status.json"), {}) or {}
    if rc == 0 and all((status.get(s) or {}).get("ok") for s in steps) and not has_layer_facts(scratch):
        steps.append(FACTS_STEP)
        rc = _run_steps(scratch, [FACTS_STEP], log, "a", timeout)
        status = _load(os.path.join(scratch, "freeze_status.json"), {}) or {}
    bad = [s for s in steps if not (status.get(s) or {}).get("ok")]
    if rc == 0 and not bad:
        return True, "", log
    detail = "; ".join(f"{s}: {(status.get(s) or {}).get('detail', 'not run')}" for s in bad) or f"exit {rc}"
    return False, detail, log


def _tail(path, n=60):
    try:
        with open(path, errors="replace") as fh:
            return fh.read().splitlines()[-n:]
    except OSError:
        return []


def cleanup(scratch):
    """Drop the regenerable heavy parts of a scratch capture (reference tensors); keep the facts."""
    for d in ("cache", "reference_io", "_cand_overlay"):
        shutil.rmtree(os.path.join(scratch, d), ignore_errors=True)
    for fn in os.listdir(scratch) if os.path.isdir(scratch) else []:
        if fn.endswith(".pt"):
            os.remove(os.path.join(scratch, fn))


def merge_into(out, decode):
    rec = _load(out, None) or {"schema": SCHEMA, "created_by": "fw_probe_decode.py"}
    rec["decode"] = decode
    rec["level"] = "static+decode" if rec.get("level") == "static" else rec.get("level", "decode")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    os.replace(tmp, out)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--scratch", default="", help="eval dir for the scratch capture (default <eval>/probe)")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--compose-only", default="", help="compose from this captured task dir, no GPU run")
    ap.add_argument("--timeout", type=int, default=10800)
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    out = a.out or os.path.join(task, "probe", "probe.json")
    t0 = time.time()
    if a.compose_only:
        dec = compose(os.path.abspath(a.compose_only))
        dec["source"] = os.path.abspath(a.compose_only)
    else:
        if not os.path.exists(os.path.join(task, "freeze_spec.json")):
            print(json.dumps({"ok": False, "error": f"{task}: no freeze_spec.json (run freeze_layer.py init first)"}))
            return 2
        scratch = scratch_dir(task, a.scratch or None)
        ok, detail, log = run_capture(task, scratch, a.timeout)
        dec = compose(scratch) if ok else {"ok": False}
        if not ok:
            dec.update(error=detail, log=log, log_tail=_tail(log), extra=read_extras(os.path.join(scratch, "probe")))
        dec["source"] = scratch
        if not a.keep:
            cleanup(scratch)
    dec["seconds"] = round(time.time() - t0, 1)
    merge_into(out, dec)
    print(f"FW_PROBE_DECODE: {'ok' if dec.get('ok') else 'FAIL'} report={out}"
          + ("" if dec.get("ok") else f" error={str(dec.get('error'))[:300]}"))
    return 0 if dec.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
