#!/usr/bin/env python3
"""S1.3 offline family check (UNPINNED tool): derive a ``mk.layer_iface/1``-like instance from an OLD frozen layer
task (044c6464 tasks: meta.json, facts/{kv,layer,checkpoint,steps,...}.json, freeze_spec.json, controls/; no tensors,
read only), map the row to its family (families.md section 3), and run ``family.resolve_instance`` + the CPU part of
``family.static_family_problems`` (J-F0, J-F1, J-F2 offline, J-F6, J-F9, J-F10).

  python3 -B tools/port_old_task_iface.py [--root $T] [--out report.md] [--json out.json] [--rows T01,T05]

``--root`` holds ``{p3,p3s,p3j,p3h,p3k}/results/freeze_index.jsonl`` (latest record per row, later file wins).
What the OLD data cannot show is stated per row: OLD facts carry no pool ``kind`` (taken from the family), no
``refusals_checked`` (deploy refusals evaluated from OLD meta / freeze_spec where possible, else carried from the OLD
freeze's own init refusals and marked ``carried``), and positional arg names only when the harness recorded them.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
FAMILIES = os.path.join(LAYER, "families")
DEFAULT_ROOT = "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/dev_t0fix"
CAMPAIGNS = ("p3", "p3s", "p3j", "p3h", "p3k")

# families.md section 3 (26 rows; T12 never froze)
ROW_FAMILY = {
    **{t: "dsv4_hc_vllm" for t in ("T01", "T02", "T03", "T04")},
    "T05": "dsv4_hc_unfused_sglang",
    **{t: "sglang_dsa_decoder" for t in ("T06", "T07", "T08", "T12")},
    **{t: "decoder_attn_indexer_2pool" for t in ("T09", "T10", "T11", "T19", "T25", "T26")},
    **{t: "decoder_residual_1pool" for t in ("T13", "T14", "T15", "T18", "T20", "T21", "T22", "T23", "T24")},
    **{t: "linear_state_decoder" for t in ("T16", "T17")},
}
RULES = ("J-F0", "J-F1", "J-F2", "J-F6", "J-F9", "J-F10")
# (rule, substring) -> why an OLD row fails it without a family defect (the report cites these; tests/test_family.py
# keeps its own per-row allow-list)
OLD_DATA_GAPS = {
    ("J-F10", "prefix_topk.json"): "OLD data gap: the GLM-I11 prefix top-k stamp lives in meta.prefix_topk; the OLD "
                                   "capture never wrote facts/prefix_topk.json (the new capture step must)",
    ("J-F10", "state_layout"): "OLD data gap: OLD facts/kv.json of the linear-attention rows has no state_layout "
                               "(only guard_record tasks recorded it); the new capture must write it",
}


def family_module():
    m = sys.modules.get("_mk_family_port")
    if m is None:
        spec = importlib.util.spec_from_file_location("_mk_family_port", os.path.join(LAYER, "judge", "family.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["_mk_family_port"] = m
        spec.loader.exec_module(m)
    return m


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def frozen_rows(root):
    """Latest freeze_index record per row over the campaigns (file order p3, p3s, p3j, p3h, p3k; later wins)."""
    rows = {}
    for c in CAMPAIGNS:
        p = os.path.join(root, c, "results", "freeze_index.jsonl")
        if not os.path.isfile(p):
            continue
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    rows[r["t"]] = r
    return rows


def _alts(hint):
    import re
    return [h.strip() for h in re.sub(r"\([^)]*\)", "", hint or "").split("|") if h.strip()]


def _spec(x):
    return {"shape": list(x.get("shape") or []), "dtype": x.get("dtype")} if isinstance(x, dict) else None


def _arg_names(fam, meta, layer, notes):
    """(positional names, kwarg names, {name: spec}) of the OLD captured call."""
    fargs = [a.rstrip("?") for a in (fam.get("call") or {}).get("args") or []]
    args = layer.get("args") or []
    kwargs = layer.get("kwargs") or {}
    specs = {}
    if layer.get("call_names"):
        names = list(layer["call_names"])
        notes.append("arg names: facts/layer.json call_names")
    elif not args and kwargs:
        for k, v in kwargs.items():
            specs[k] = _spec(v)
        notes.append("arg names: facts/layer.json kwargs")
        return [], list(kwargs), specs
    else:
        names = [None] * len(args)
        c = meta.get("compare") or {}
        if c.get("form") == "decoder_residual":
            for key, nm in (("hidden_arg", "hidden_states"), ("residual_arg", "residual")):
                i = c.get(key)
                if isinstance(i, int) and 0 <= i < len(names):
                    names[i] = nm
        for o in c.get("outputs") or []:
            i = o.get("arg")
            if isinstance(i, int) and 0 <= i < len(names) and o.get("name") in fargs:
                names[i] = o["name"]
        rest = [a for a in fargs if a not in names]
        for i, n in enumerate(names):
            if n is None and rest:
                names[i] = rest.pop(0)
        notes.append("arg names: meta.compare indices (hidden_arg / residual_arg / outputs[].arg), the rest in "
                     "family order (OLD recorded no call_names)")
    for i, n in enumerate(names):
        specs[n] = _spec(args[i]) if i < len(args) else None
    return names, [], specs


def _deploy_eval(text, ctx):
    """(holds, evidence) for a deploy refusal from OLD meta / freeze_spec; holds None = not evaluable offline."""
    ph, fw, flags = ctx["phases"], ctx["fw"], ctx["flags"]
    t = text.strip()
    tv = "target_verify" in ph
    if t.startswith("framework == 'sglang'"):
        if fw != "sglang":
            return False, f"framework {fw}"
        return bool(ctx["linear_layer"]), f"cfg layer_types[j] linear_attention: {ctx['linear_layer']}"
    if t.startswith(("phase target_verify", "phase == 'target_verify'")):
        return (False, f"phases {ph}") if not tv else (None, "")
    if t.startswith("serve flags carry --speculative-config"):
        return ("--speculative-config" in flags and ph == ["decode"]), f"serve_flags spec={'--speculative-config' in flags}, phases {ph}"
    if t.startswith("prefix caching enabled"):
        return ("--no-enable-prefix-caching" not in flags), "serve_flags " + (
            "--no-enable-prefix-caching" if "--no-enable-prefix-caching" in flags else "without --no-enable-prefix-caching")
    if t.startswith("image == 'v0.5.23"):
        return ("0.5.23" in ctx["version"] and ctx["gfx"] == "gfx942"), f"framework {ctx['version']} on {ctx['gfx']}"
    if t.startswith("topk_out and phase target_verify"):
        return (False, f"topk_out {ctx['topk_out']}, phases {ph}") if not (ctx["topk_out"] and tv) else (None, "")
    if t.startswith(("attention-DP", "attn_dp")):
        return ("--enable-dp-attention" in flags), "serve_flags " + ("--enable-dp-attention" if
                                                                     "--enable-dp-attention" in flags else "no dp-attention")
    if t.startswith("no MT spec"):
        return (ph == ["decode"] and not ctx["ctx_mix"]), f"phases {ph}, ctx_mix {bool(ctx['ctx_mix'])}"
    if t.startswith("image is stock SGLang 20261126"):
        return ("20261126" in ctx["version"] and ctx["gfx"] == "gfx942"), f"framework {ctx['version']}"
    if t.startswith("gfx in gfx95"):
        return ctx["gfx"].startswith("gfx95"), f"gfx {ctx['gfx']}"
    if t.startswith("fused mHC"):
        return bool(ctx["fused"]), f"prev_* args non-null: {ctx['fused']}"
    if t.startswith("layer returns its own top-k"):
        return bool(ctx["topk_out"]), f"meta.compare.topk_out {bool(ctx['topk_out'])}"
    return None, ""


def derive_iface(task, fam, fam_sha, cfg):
    """(iface dict, meta view, notes) of an OLD frozen task."""
    F = family_module()
    notes = []
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    kv = _json(os.path.join(task, "facts", "kv.json"), {}) or {}
    layer = _json(os.path.join(task, "facts", "layer.json"), {}) or {}
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    controls = _json(os.path.join(task, "controls", "controls.json"), {}) or {}
    mv = dict(meta)
    mv["phases"] = spec.get("phases") or (meta.get("mt") or {}).get("phases") or ["decode"]
    mv.setdefault("steps", spec.get("steps"))
    fw = (meta.get("framework") or {}).get("name")
    pos, kwn, specs = _arg_names(fam, meta, layer, notes)
    c = meta.get("compare") or {}
    outs = layer.get("out") or []
    out_names = []
    if c.get("form") == "carried":
        out_names = [o.get("name") for o in c.get("outputs") or []]
        notes.append("output names: meta.compare.outputs (OLD freeze_layer.io_roles:746 lists them in return order)")
    else:
        out_names = ["hidden_states", "residual"]
    # MKDRAFT5: a drafter (meta.mt.schema mk.mt/2) records (branch, residual, seed) per step; its third output IS the
    # returned top-k (the family output seed_out, compare index_set via meta.compare.topk_out), never a 4th output
    drafter = ((meta.get("mt") or {}).get("schema")) == "mk.mt/2"
    if drafter and c.get("topk_out"):
        out_names = out_names + ["seed_out"]
        notes.append("drafter: the third recorded output is seed_out (the returned top-k, extra.topk_out)")
    outputs = []
    j = 0
    for i, o in enumerate(outs):
        if o is None:
            continue
        nm = out_names[j] if j < len(out_names) else f"out{i}"
        j += 1
        outputs.append({"name": nm, **(_spec(o) or {})})
    topk = c.get("topk_out")
    if topk and drafter:
        for o in outputs:
            if o["name"] == "seed_out":
                o.update(source="extra.topk_out", dtype=topk.get("dtype", o.get("dtype")))
    elif topk:
        fact = _json(os.path.join(task, "facts", "topk_out.json"), {}) or {}
        shp = ((fact.get("steps") or [{}])[0] or {}).get("shape")
        outputs.append({"name": "topk_indices", "shape": shp, "dtype": topk.get("dtype", "int32"),
                        "source": "extra.topk_out"})
        notes.append("topk_indices output: captured as extra.topk_out (facts/topk_out.json)")
    fpools = (fam.get("state") or {}).get("kv_pools") or []
    pools = []
    for cch in kv.get("caches") or []:
        path = cch.get("path")
        fp = next((p for p in fpools if path in _alts(p.get("path_hint"))), None)
        pools.append({"name": fp["name"] if fp else path, "path": path, "kind": fp.get("kind") if fp else None,
                      "fmt": cch.get("value_format"), "page_size": cch.get("block_size"),
                      "entries_per_block": cch.get("entries_per_block"), "window": cch.get("window")})
    if pools:
        notes.append("pool kind: from the family (OLD facts/kv.json records none)")
    fdef = ((fam.get("state") or {}).get("deferred_state") or {}).get("inputs") or {}
    deferred = {k: (specs.get(k) or {}).get("shape") for k in fdef if specs.get(k) is not None}
    env0 = F.family_env(task, mv, fam, {"layer": {"index": meta.get("representative_index")}}, cfg=cfg)
    index_sets = []
    for oname, decl in (meta.get("index_sets") or {}).items():
        match = None
        for s in (fam.get("compare") or {}).get("index_sets") or []:
            try:
                ok = not s.get("when") or F._truthy(F.eval_expr(s["when"], env0))
            except F.ExprError:
                ok = False
            if ok and s.get("canonical") == decl.get("rule"):
                match = s["name"]
                break
        index_sets.append({"name": match or oname, "canonical": decl.get("rule"), "old_name": oname})
    if index_sets:
        notes.append("index sets: OLD meta.index_sets mapped to the family set by canonical rule")
    ctl = set(controls) if isinstance(controls, dict) else set()
    fmts = " ".join(str(x.get("value_format")) for x in kv.get("caches") or [])
    linear = False
    if isinstance(cfg, dict):
        lt = F._Cfg(cfg, F.CONFIG_SUBKEYS).get("layer_types")
        li = meta.get("representative_index")
        linear = isinstance(lt, list) and isinstance(li, int) and li < len(lt) and lt[li] == "linear_attention"
    prefix = ""
    for cch in kv.get("caches") or []:
        k, p = cch.get("key") or "", cch.get("path") or ""
        if p and k.endswith("." + p):
            prefix = k[:-len(p) - 1]
            break
    attrs = {}
    sd = _json(os.path.join(task, "facts", "sgl_dsv4.json"))
    if isinstance(sd, dict) and "hc_fused" in sd:
        attrs["use_fused_mhc_post_pre"] = sd["hc_fused"]
        notes.append("layer attrs: use_fused_mhc_post_pre from facts/sgl_dsv4.json hc_fused")
    iface = {
        "schema": F.IFACE_SCHEMA_ID, "family": fam["family"], "family_sha": fam_sha,
        "framework": {"name": fw, "commit": (meta.get("framework") or {}).get("commit"),
                      "image_digest": (meta.get("framework") or {}).get("image_digest"), "gfx": meta.get("gfx")},
        "layer": {"target_callable": meta.get("target_callable"), "class": layer.get("layer"),
                  "index": meta.get("representative_index"), "prefix": prefix, "attrs": attrs},
        "call": {"positional": pos, "kwargs": kwn,
                 "framework_args": list(F._framework_args(fam, fw)),
                 "returns": "tuple" if len(outs) > 1 else "tensor", "returns_len": len(outs)},
        "inputs": specs,
        "pools": pools,
        "state": {"shared": [], "deferred": {"inputs": deferred} if deferred else None},
        "outputs": outputs,
        "compare": {"form": c.get("form"), "router": c.get("router"), "index_sets": index_sets,
                    "topk_out": bool(topk)},
        "iface": {"tp": meta.get("tp"), "norms": len([n for n in ctl if "norm" in n]),
                  "router": c.get("router"), "kv_fp8": "fp8" in fmts or "fp8" in str((meta.get("regime") or {})
                                                                                     .get("kv_cache_dtype")),
                  "attention_sink": "drop_attention_sink" in ctl, "attn_output_gate": "skip_attn_output_gate" in ctl,
                  "own_indexer": any("indexer" in str(x.get("path")) for x in kv.get("caches") or []),
                  "hash_router": str(meta.get("layer_kind", "")).endswith("hash")},
        "refusals_checked": [],
        "probe_observed": [],
        "_port": {"task": task, "notes": notes},
    }
    ctx = {"phases": mv["phases"], "fw": fw, "flags": list((meta.get("regime") or {}).get("serve_flags") or []),
           "version": str((meta.get("framework") or {}).get("version")), "gfx": str(meta.get("gfx") or ""),
           "topk_out": bool(topk), "ctx_mix": spec.get("ctx_mix") or (meta.get("mt") or {}).get("ctx_mix"),
           "fused": [k for k in ("prev_residual", "prev_post", "prev_comb") if specs.get(k) is not None],
           "linear_layer": linear}
    carried = 0
    for r in (fam.get("applies_to") or {}).get("refuse_when") or []:
        if "deploy" not in r:
            continue
        holds, ev = _deploy_eval(r["deploy"], ctx)
        if holds is None:
            carried += 1
            holds, ev = False, "carried: not evaluable from OLD data; the OLD freeze passed its own init refusals"
        iface["refusals_checked"].append({"why": r.get("why", ""), "holds": holds, "evidence": ev})
    n = len(iface["refusals_checked"])
    if n:
        notes.append(f"deploy refusals: {n - carried} evaluated from OLD meta / freeze_spec, {carried} carried")
    return iface, mv, notes


def check_row(t, rec, families_dir=FAMILIES):
    """Result dict of one frozen row."""
    F = family_module()
    task = rec["task"]
    fname = ROW_FAMILY.get(t)
    res = {"row": t, "family": fname, "task": task, "resolve": [], "rules": {r: [] for r in RULES}, "notes": []}
    if fname is None:
        res["resolve"] = [f"row {t} has no family in families.md section 3"]
        return res
    fpath = os.path.join(families_dir, fname + ".json")
    with open(fpath, "rb") as fh:
        fam_sha = hashlib.sha256(fh.read()).hexdigest()
    fam = F.load_family(fpath)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    cfg = F.load_cfg(task, meta)
    if cfg is None:
        res["notes"].append("model config unavailable (meta.model_path/config.json)")
    iface, mv, notes = derive_iface(task, fam, fam_sha, cfg)
    res["notes"] += notes
    res["iface"] = iface
    env = F.family_env(task, mv, fam, iface, cfg=cfg)
    res["resolve"] = F.resolve_instance(fam, iface, env=env)
    for p in F.static_family_problems(task, mv, fam, iface, cfg=cfg):
        rule = p.split(":", 1)[0]
        res["rules"].setdefault(rule, []).append(p)
    return res


def check_all(root, rows_filter=None):
    out = []
    for t, rec in sorted(frozen_rows(root).items()):
        if rows_filter and t not in rows_filter:
            continue
        if rec.get("status") == "freeze_failed":
            out.append({"row": t, "family": ROW_FAMILY.get(t), "skipped": f"status {rec.get('status')}"})
            continue
        out.append(check_row(t, rec))
    return out


def _cell(probs):
    return "ok" if not probs else f"FAIL ({len(probs)})"


def render(results, root):
    lines = ["# S1.3 offline family resolve (OLD frozen rows vs `layer/families/*.json`)", "",
             f"Generated by `layer/tools/port_old_task_iface.py --root {root}` (read only; no tensors). Each row's "
             "`layer_iface`-like instance is derived from the OLD task's meta.json / facts / freeze_spec.json / "
             "controls; `resolve` = `family.resolve_instance`, the J-F columns = `family.static_family_problems` "
             "(CPU part). Explained failures: section 2. Family defects this check exposed were fixed in the families "
             "and are logged in `layer/families/CHANGES.md` (C-3 T19 model_type, C-5 linear refusal, C-8 SGLang "
             "forward_batch, C-11 topk_out.json, C-12 DSv4 output order, C-15 T03 single cache, C-16 T05 call / "
             "returns, C-18 sgl_dsv4.json keys).", "",
             "| row | family | resolve | J-F0 | J-F1 | J-F2(offline) | J-F6 | J-F9 | J-F10 | notes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r.get("skipped"):
            lines.append(f"| {r['row']} | {r.get('family')} | skipped | | | | | | | {r['skipped']} (never frozen) |")
            continue
        rl = r["rules"]
        lines.append("| " + " | ".join([r["row"], r["family"], _cell(r["resolve"])] + [_cell(rl.get(k)) for k in RULES]
                                        + ["; ".join(r["notes"])]) + " |")
    lines += ["", "## 2. Problems (verbatim)", ""]
    any_p = False
    for r in results:
        probs = list(r.get("resolve") or []) + [p for k in RULES for p in (r.get("rules") or {}).get(k, [])]
        if probs:
            any_p = True
            lines.append(f"- **{r['row']}** ({r['family']}):")
            for p in probs:
                why = next((w for (rule, sub), w in OLD_DATA_GAPS.items() if p.startswith(rule + ":") and sub in p),
                           "UNEXPLAINED")
                lines.append(f"  - `{p}` -- {why}")
    if not any_p:
        lines.append("none")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.environ.get("MK_T", DEFAULT_ROOT))
    ap.add_argument("--out", help="markdown report path")
    ap.add_argument("--json", help="json results path")
    ap.add_argument("--rows", help="comma-separated rows")
    a = ap.parse_args(argv)
    res = check_all(a.root, set(a.rows.split(",")) if a.rows else None)
    md = render(res, a.root)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(md)
    else:
        sys.stdout.write(md)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump([{k: v for k, v in r.items() if k != "iface"} for r in res], fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
