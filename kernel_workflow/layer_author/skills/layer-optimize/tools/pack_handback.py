#!/usr/bin/env python3
"""Pack the handback (method tool, unpinned; OLD handback.py:pack:1486). Reads the ACCEPTING cold verdict of the work
dir -- ``verdict/optimize.json`` when its status is ``accepted`` (kernel_src = ``W/optimize/installed/kernel_src``),
else ``verdict/direct.json`` (kernel_src = ``W/direct/installed/kernel_src``) -- the frozen task snapshot and the
locked Contract (``W/contract``), and writes ``--out`` (default ``W/handback``): kernel_src/, support.json, init.py,
ut_result.json (bound to the accepting verdict by sha256), notes.md, handback.json. The judge
(``judge/handback_check.py``, ``cold_verify verify final``) recomputes everything; nothing here is evidence.

    python3 -B pack_handback.py --task-snapshot <T>/verdict/ut.snapshot --work <W> [--out <W>/handback]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import sys
import time

sys.dont_write_bytecode = True
TOOLS = os.path.dirname(os.path.abspath(__file__))
LA = os.path.abspath(os.path.join(TOOLS, "..", "..", ".."))
JUDGE = os.path.join(LA, "judge")
if JUDGE not in sys.path:
    sys.path.insert(0, JUDGE)

import handback_check as HC  # noqa: E402  (support_of, regimes_of, the K2 rewrite: one rule for pack and check)
import prod_timing as HC_PROD  # noqa: E402  (MKPROD: the report-only production-regime speed record, one summary)

TEMPLATE_DIR = HC.TEMPLATE_DIR
REFUSAL_FALLBACK = HC.REFUSAL_FALLBACK
_json, _write_json, _sha, _files, _case_key, regimes_of = (HC._json, HC._write_json, HC._sha, HC._files, HC._case_key,
                                                          HC.regimes_of)


# from: kernel_workflow/layer/scripts/handback.py:_template_doc:748 @044c6464
def _template_doc(name):
    try:
        with open(os.path.join(TEMPLATE_DIR, name)) as fh:
            return ast.get_docstring(ast.parse(fh.read())) or ""
    except (OSError, SyntaxError):
        return ""

# from: kernel_workflow/layer/scripts/handback.py:INIT_DESC:756 @044c6464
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


# from: kernel_workflow/layer/scripts/handback.py:init_py:776 @044c6464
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


# from: kernel_workflow/layer/scripts/handback.py:_template_headings:830 @044c6464
def _template_headings():
    try:
        with open(os.path.join(TEMPLATE_DIR, "notes.md")) as fh:
            return [ln[2:].strip() for ln in fh if ln.startswith("- ")]
    except OSError:
        return []


# from: kernel_workflow/layer/scripts/handback.py:_fw_line:838 @044c6464
def _fw_line(meta):
    fw = meta.get("framework") or {}
    bits = [f"{k} {str(fw[k])[:12] if k == 'src_commit' else fw[k]}" for k in ("commit", "src_commit", "image_digest")
            if fw.get(k)]
    return f"{fw.get('name') or '?'} {fw.get('version') or '(version not recorded)'}" + (f" ({', '.join(bits)})" if bits else "")


# from: kernel_workflow/layer/scripts/handback.py:notes_md:845 @044c6464 cut: CS.stage_list -> the stages.json 'stages' list (contract_stage.stage_list:1357, inlined); gate = the accepting verdict
def notes_md(kind, task, contract, gate, support, refusals, lhbnc):
    heads = _template_headings() + [""] * 4
    sj = (_json(os.path.join(contract, "stages.json"), {}) if contract else {}) or {}
    stages = (sj.get("stages", []) if isinstance(sj, dict) else list(sj)) if isinstance(sj, dict) else []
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
              f"speed (MKPROD): vs native in the run regime {gate.get('speedup')} (the gates' deterministic regime); "
              f"{HC_PROD.summary(gate.get('prod_timing'))} -- the comparable deployment number, report-only.",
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
                  f"phases {support['phases']}" + (f", cases {[_case_key(c) for c in support['cases']]}"
                                                   if support.get("cases") else ""), ""]
    return "\n".join(lines)



# new: M2-P1 (replaces OLD accepted_state:672 -- install records -- by the accepting cold verdict, S-20)
def accepting_state(work):
    """``(verdict path, verdict, kernel_src dir, accepted_from, problems)``: the accepted optimize verdict when there
    is one, else the direct verdict (it must be ok)."""
    vdir = os.path.join(work, "verdict")
    opt = _json(os.path.join(vdir, "optimize.json"))
    if isinstance(opt, dict) and opt.get("ok") and opt.get("status") == "accepted" and opt.get("winner"):
        return (os.path.join(vdir, "optimize.json"), opt, os.path.join(work, "optimize", "installed", "kernel_src"),
                "optimize", [])
    d = _json(os.path.join(vdir, "direct.json"))
    if not isinstance(d, dict) or not d.get("ok"):
        return None, None, None, None, [f"{vdir}/direct.json: missing or not ok (no accepted kernel to hand back)"]
    return os.path.join(vdir, "direct.json"), d, os.path.join(work, "direct", "installed", "kernel_src"), "direct", []


# new: M2-P1 (OLD ut_result_of:721 over the accepting verdict instead of a gate file + install record)
def ut_result_of(task, verdict_path, verdict, frm, ks_sha, required_gpu_count):
    run = _json(os.path.join(task, "run", "ut_result.json"), {}) or {}
    sha, speedup, _ = HC.accepted_of(verdict)
    gate = verdict.get("winner") if frm == "optimize" else verdict
    l1 = ((verdict.get("checks") or {}).get("l1") or {}) if frm == "direct" else {}
    out = {"schema": HC.UT_RESULT_SCHEMA, "status": "PASS" if sha else "FAIL",
           "kernel_src_sha256": ks_sha, "kernel_src_hash": "tree_sha: sha256 over (relative path, file sha256) of "
                                                           "kernel_src/, __pycache__ and *.pyc excluded",
           "gated_kernel_src_sha256_verdict": sha, "accepted_from": frm, "accepting_verdict": verdict_path,
           "accepting_verdict_sha256": _sha(verdict_path),
           "correctness": l1.get("correctness") or ("PASS" if sha else None), "speedup": speedup, "speedup_vs": "native",
           # MKPROD (report-only): the same kernel vs native timed in the production regime; never a criterion
           "speedup_vs_native_prod": (verdict.get("prod_timing") or {}).get("speedup_vs_native_prod"),
           "prod_timing": verdict.get("prod_timing"),
           "launches_per_layer": (gate or {}).get("launches_per_layer"),
           "native_launches_per_layer": verdict.get("native_launches_per_layer"),
           "warnings": verdict.get("warnings") or [], "required_gpu_count": required_gpu_count,
           "task": {k: run.get(k) for k in ("status", "verdict_sha", "required_gpu_count", "ut_mode", "input_source")},
           "kv_write_rule": "at most one code of the cache format (harness_lib.correct_kv_cache; design v3 §7.3 #5)"}
    return out


# from: kernel_workflow/layer/scripts/handback.py:pack:1486 @044c6464 cut: lm_form; accepted_state (install records) -> accepting_state (the cold verdicts, S-20); contract dir = W/contract; CS.load_refusals -> contract_finish.load_refusals; kernel_src from W/{optimize,direct}/installed (never the task); manifest sources name verdict files
def pack(task, work, out):
    task, work, out = (os.path.abspath(p) for p in (task, work, out))
    meta, kind, bind = HC._layer(task)
    res = {"ok": False, "out": out, "task": task, "problems": [], "warnings": []}
    vpath, verdict, ks, frm, problems = accepting_state(work)
    res["problems"] += problems
    # MKREV: the judged Contract bytes (cold_verify lock snapshot), not the live dir an agent may still edit; the final
    # verify re-derives support.json from that same snapshot
    snap = os.path.join(work, "verdict", "contract.snapshot", "contract")
    contract = snap if os.path.isdir(snap) else os.path.join(work, "contract")
    refusals, rp = HC._load_refusals(contract)
    res["problems"] += [f"contract {contract}: {p}" for p in rp]
    if res["problems"]:
        return res
    res["problems"] += HC.phase_problems(task, meta, "handback pack")
    res["problems"] += HC.regime_problems(task, meta)
    if res["problems"]:
        return res
    lh = HC.lhbnc_check(task, meta, contract)
    res["warnings"] += lh["warnings"]
    extra = [lh["refusal"]] if lh["refusal"] else []
    support, full = HC.support_of(task, meta, contract, [dict(r, source="contract") for r in refusals] + extra, ks=ks)
    want, _, _ = HC.accepted_of(verdict)
    if not os.path.isdir(ks):
        res["problems"].append(f"{ks}: no installed kernel_src (cold_verify accept direct / verify optimize installs it)")
        return res
    tmp = out + ".packing"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    shutil.copytree(ks, os.path.join(tmp, "kernel_src"), symlinks=False,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    ks_sha = HC.FG.tree_sha(os.path.join(tmp, "kernel_src"))
    if ks_sha != want:
        shutil.rmtree(tmp, ignore_errors=True)
        res["problems"].append(f"the copied kernel_src hashes {ks_sha[:12]}, not the accepted {str(want)[:12]} ({vpath})")
        return res
    rewritten, rw_warnings = HC.delivery_rewrite(os.path.join(tmp, "kernel_src"))
    res["warnings"] += rw_warnings
    rewrite = {}
    if rewritten:
        rewrite = {"gated_kernel_src_sha256": ks_sha,
                   "delivery_rewrite": {"rule": HC.REWRITE_RULE, "files": rewritten}}
        ks_sha = HC.FG.tree_sha(os.path.join(tmp, "kernel_src"))
    _write_json(os.path.join(tmp, "support.json"), support)
    with open(os.path.join(tmp, "init.py"), "w") as fh:
        fh.write(init_py(kind, desc=HC.desc_framework(os.path.join(tmp, "kernel_src")) is not None))
    _write_json(os.path.join(tmp, "ut_result.json"),
                dict(ut_result_of(task, vpath, verdict, frm, ks_sha, support["required_gpu_count"]), **rewrite))
    gate = dict(verdict.get("winner") or {}, phase="optimize") if frm == "optimize" else dict(verdict, phase="direct")
    gate.setdefault("native_launches_per_layer", verdict.get("native_launches_per_layer"))
    gate["prod_timing"] = verdict.get("prod_timing")      # MKPROD: notes.md shows both speed numbers
    with open(os.path.join(tmp, "notes.md"), "w") as fh:
        fh.write(notes_md(kind, task, contract, gate, support, full, lh))
    files = {rel: _sha(os.path.join(tmp, rel)) for rel in _files(tmp)}
    manifest = {
        "schema": HC.HANDBACK_SCHEMA, "layer_kind": kind, "task": task, "work": work,
        "candidate_bind": bind, "kernel_src_sha256": ks_sha, "files": files,
        "sources": {
            "kernel_src": {"from": ks, "accepted_from": frm, "accepting_verdict": vpath,
                           "accepting_verdict_sha256": _sha(vpath)},
            "support.json": {"freeze": os.path.join(task, "meta.json"), "contract": contract,
                             "framework": os.path.join(task, "meta.json"),
                             "kv_layout": [f"kernel_src/{HC.FG.KV_LAYOUT_FILE}", f"kernel_src/{HC.FG.GUARD_FILE}"],
                             "required_gpu_count": [os.path.join(task, "meta.json"),
                                                    os.path.join(task, "run", "requested_kernel.json")]},
            "init.py": {"template": "knowledge/handback_template/init.py", "mode": "warm-up (design v3 §7.3 #3)"},
            "ut_result.json": {"accepting_verdict": vpath, "task_run": os.path.join(task, "run", "ut_result.json")},
            "notes.md": {"template": "knowledge/handback_template/notes.md", "draft": True}},
        "refusals": full, "lhbnc": {k: v for k, v in lh.items() if k != "warnings"},
        **regimes_of(task, meta), "packed_at": time.time(), **rewrite}
    _write_json(os.path.join(tmp, HC.MANIFEST), manifest)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.rename(tmp, out)
    res.update(ok=True, kernel_src_sha256=ks_sha, files=sorted(files) + [HC.MANIFEST], support=support,
               refusals=[r["what"] for r in full], lhbnc=lh["lhbnc"], accepted_from=frm, accepting_verdict=vpath,
               speedup=gate.get("speedup"),
               speedup_vs_native_prod=(verdict.get("prod_timing") or {}).get("speedup_vs_native_prod"),
               prod_timing_status=(verdict.get("prod_timing") or {}).get("status"), deploy_regime=manifest["deploy_regime"],
               deploy_regime_check=manifest["deploy_regime_check"])
    if rewrite:
        res.update(gated_kernel_src_sha256=rewrite["gated_kernel_src_sha256"], delivery_rewrite=sorted(rewritten))
    return res


# new: M2-P1
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--task-snapshot", required=True, help="<task>/verdict/ut.snapshot (the frozen task as judged)")
    ap.add_argument("--work", required=True, help="the layer_author work dir W")
    ap.add_argument("--out", default="", help="default <W>/handback")
    a = ap.parse_args(argv)
    try:
        r = pack(a.task_snapshot, a.work, a.out or os.path.join(a.work, "handback"))
    except SystemExit as e:
        if isinstance(e.code, int):
            raise
        r = {"ok": False, "problems": [str(e)]}
    print(json.dumps(r, default=str))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
