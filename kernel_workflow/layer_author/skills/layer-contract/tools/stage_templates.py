#!/usr/bin/env python3
"""Op templates on real stage tasks: which template a stage asked for, what it derives to, filling it.

A stage of ``stages.json`` opts in with a ``template`` entry (the Contract writes it):

    "template": {"op": "rope_kv",
                 "backend": "vllm/TRITON_ATTN_DIFFKV",      # optional: a knowledge/backends table
                 "deploy": {"gfx": "gfx942", ...},           # the table's inputs (backend_table.py)
                 "op_params": {"kv_scale": "div", ...}}      # optional: given directly / overriding

``stage_scaffold.py build`` calls :func:`match`: the op_params are the table's resolution of ``deploy`` with
``op_params`` on top, and the template's ``params.derive`` must accept the stage's op_spec at every width with the
same parameters apart from ``WIDTH`` (one filled copy serves every width). The result goes into
``op_spec.json`` ``template`` and a section of ``AUTHORING.md``; a template that does not fit says
why there, and the author writes the stage, reading that template (or the stage's
``reference_templates`` / the closest op kind, :func:`reference_ops`) as a reference. Nothing here changes how the stage is
judged: the gate compares against the stage's float64 reference as for any candidate, and the
template files are not pinned, so editing a template does not invalidate a built task.

  stage_templates.py list
      The templates in the library: op, directory, version.
  stage_templates.py fill --task STAGE_DIR --workspace WS [--force]
      Writes WS/kernel_src/<stage_fn>.py (the template's device function, parameter block filled,
      renamed to the stage's), WS/kernel_src/mk_stage.py and WS/kernel_src/mk_runtime/ from the
      task's op_spec.json ``template``. Refuses to overwrite an authored file without --force.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "knowledge", "op_templates")
TEMPLATE_FILES = ("template.md", "params.py", "op_model.py", "provenance.json")
RUNTIME_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "runtime", "mk_runtime")


def _device_fn(stage_id):
    return "stage_" + re.sub(r"\W", "_", str(stage_id))


def device_file(op):
    """The template's one ``stage_<op>.py``; its device function has the file's stem as its name."""
    d = os.path.join(TEMPLATES, op)
    src = [f for f in sorted(os.listdir(d)) if f.startswith("stage_") and f.endswith(".py")]
    if len(src) != 1:
        raise ValueError(f"template {op}: expected one stage_<op>.py, found {src}")
    return src[0]


def available():
    """Ops whose directory has every library file and one device file (a template in progress has not)."""
    out = []
    for op in sorted(os.listdir(TEMPLATES)) if os.path.isdir(TEMPLATES) else []:
        d = os.path.join(TEMPLATES, op)
        if not os.path.isdir(d) or not all(os.path.isfile(os.path.join(d, f)) for f in TEMPLATE_FILES):
            continue
        try:
            device_file(op)
        except ValueError:
            continue
        out.append(op)
    return out


def load_params(op):
    """The template's ``params`` module, by path and under its own module name: a template directory
    holds ``mk_stage.py`` / ``stage_<op>.py`` that must never shadow a stage task's on ``sys.path``."""
    name = f"_op_template_params_{op}"
    spec = importlib.util.spec_from_file_location(name, os.path.join(TEMPLATES, op, "params.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def version(op):
    """``provenance.json`` version + the hash of the code a fill copies (device file, mk_stage, params)."""
    d = os.path.join(TEMPLATES, op)
    with open(os.path.join(d, "provenance.json")) as fh:
        v = json.load(fh).get("version")
    h = hashlib.sha256()
    for f in (device_file(op), "mk_stage.py", "params.py"):
        with open(os.path.join(d, f), "rb") as fh:
            h.update(fh.read())
    return {"version": v, "sha256": h.hexdigest()[:12]}


def _resolve(req, framework, version_mismatch=None):
    """``(op_params, backend_info, reasons)`` from the request's backend table and explicit op_params.
    ``version_mismatch``: the draft's ``draft_report.json`` list (V1); when it lists this (table, op), every
    table-derived op_param not already unverified gets ``["version_mismatch"]`` and ``backend_info`` carries
    ``version_mismatch`` (the entry's versions)."""
    explicit = dict(req.get("op_params") or {})
    backend = req.get("backend")
    if not backend:
        return explicit, None, []
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import backend_table as BT
    import frameworks as FW
    fw, _, name = backend.rpartition("/")
    fw = fw or framework or FW.DEFAULT
    try:
        table = BT.load(name, fw)
    except (OSError, ValueError) as e:
        return explicit, {"backend": backend}, [f"backend table {backend}: {e}"]
    op = req["op"]
    if op not in table.get("ops", {}):
        return explicit, {"backend": backend}, [f"backend table {backend} has no op {op!r} "
                                                f"(it has {sorted(table.get('ops', {}))})"]
    try:
        r = BT.resolve(table, op, dict(req.get("deploy") or {}))
    except BT.RuleError as e:
        return explicit, {"backend": backend}, [f"backend table {backend}: {e}"]
    reasons = []
    if r["missing"]:
        reasons.append(f"deploy is missing {r['missing']} (the inputs of {backend}'s {op} op; "
                       f"`backend_table.py` documents where each is read)")
    reasons += [f"out of the template's scope on {backend}: {w}" for w in r["out_of_scope"]]
    got = dict(r["op_params"])
    info = {"backend": f"{fw}/{name}", "deploy": dict(req.get("deploy") or {}), "defaulted": r["defaulted"],
            "unverified": {k: v for k, v in r["unverified"].items() if k not in explicit},
            "overridden": {k: {"table": got[k], "given": explicit[k]} for k in explicit
                           if k in got and got[k] != explicit[k]}}
    if r.get("verify_lifted"):
        # the table's multi-token refusals a declared chain verify Q lifted (backend_table.verify_lifted)
        info["verify_lifted"] = list(r["verify_lifted"])
    vm = next((e for e in version_mismatch or [] if isinstance(e, dict) and e.get("table") == info["backend"]
               and e.get("op") == op), None)
    if vm is not None:
        info["version_mismatch"] = {k: vm.get(k) for k in ("table", "framework", "packages") if k in vm}
        for k in got:
            if k not in explicit and k not in info["unverified"]:
                info["unverified"][k] = ["version_mismatch"]
    got.update(explicit)
    return got, info, reasons


def _q_aware(P):
    """Does the template's ``params.derive`` take ``q_per_req`` (a template whose rows read a sequence: it decides
    itself whether it runs verify rows)? A template without it computes each token row on its own (a GEMV, a norm,
    the experts, the router): a verify step of T token rows is its width T."""
    import inspect
    try:
        return "q_per_req" in inspect.signature(P.derive).parameters
    except (TypeError, ValueError):
        return False


def verify_cases(ospec, layer_meta):
    """``[(T, Q)]`` of the stage's target_verify steps, in order, distinct: ``op_spec.cases`` (``{"phase",
    "width", "q_per_req"}``, the support triples) when the op_spec lists them, else the layer task's
    (``mt_cases.support_cases(meta)``); [] for every task without a verify phase (all tasks frozen before it)."""
    cases = (ospec or {}).get("cases")
    if cases is None:
        mt = (layer_meta or {}).get("mt") if isinstance(layer_meta, dict) else None
        if not isinstance(mt, dict) or "target_verify" not in (mt.get("phases") or []):
            return []
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import mt_cases
        cases = mt_cases.support_cases(layer_meta)
    out = []
    for c in cases or []:
        if not isinstance(c, dict) or c.get("phase", c.get("regime")) != "target_verify":
            continue
        tq = (int(c["width"]), int(c.get("q_per_req", 1)))
        if tq not in out:
            out.append(tq)
    return out


def _deploy_verify_cases(req, ospec):
    """``[(T, Q)]`` read off a table request whose ``deploy`` itself declares a chain verify (``verify_q``: what
    ``contract_draft`` writes for a target_verify task, and what lifts the table's multi-token refusals) when the
    caller knows no verify cases (an op_spec without ``cases``, a layer meta without ``mt``: the Contract's CPU
    re-check ``contract_stage._template_derives``): Q x R for R in 1 and the op_spec's widths (the task's verify
    request counts are not in the request; the refusals that matter -- mla_decode / delta_rule_decode for every
    Q > 1, kv_write 'fold' -- depend on Q only). A request the table lifts is thus derived at verify widths like the
    stage scaffold derives it, never at the decode widths alone. [] without a declared ``verify_q`` (every request
    before phase C, every non-verify task)."""
    if not isinstance(req, dict) or not req.get("backend") or "cases" in (ospec or {}):
        return []
    v = (req.get("deploy") or {}).get("verify_q")
    if v is None or v == []:
        return []
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import backend_table as BT
    try:
        qs = BT.declared_qs(v)
    except BT.RuleError:
        return []           # _resolve reports the unreadable declaration
    rs = sorted({1} | {int(w) for w in (ospec or {}).get("widths") or [1]})
    return [(R * Q, Q) for Q in qs for R in rs]


def _with_verify_deploy(req, layer_meta):
    """``req`` with the task's declared verify (``backend_table.verify_deploy``) in its deploy where the Contract
    did not state it; ``req`` itself for a task without a verify phase."""
    if not isinstance(req, dict) or not req.get("backend"):
        return req
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import backend_table as BT
    add = BT.verify_deploy(layer_meta)
    dep = dict(req.get("deploy") or {})
    add = {k: v for k, v in add.items() if k not in dep}
    return dict(req, deploy=dict(dep, **add)) if add else req


def match(st, ospec, layer_meta, version_mismatch=None):
    """The stage's template, derived; None when the stage did not ask for one. ``version_mismatch``: the
    draft report's V1 list (None: as before).

    A task with target_verify steps (:func:`verify_cases`): the template must also derive at each verify step's
    width T -- with ``q_per_req=Q`` when its ``derive`` takes it (:func:`_q_aware`; it refuses what it cannot
    run), else as T independent token rows -- with the same parameters apart from ``WIDTH``, so the decode and
    verify launches share one filled copy (Q is a launch argument, never a filled parameter). The task's declared
    verify (``backend_table.verify_deploy``) joins the table request's deploy where the Contract did not state
    it. Without known verify cases, a table request whose deploy declares ``verify_q`` is derived at
    :func:`_deploy_verify_cases` (the Contract's re-check sees the refusals the stage scaffold sees)."""
    req = st.get("template")
    if not req:
        return None
    vcases = verify_cases(ospec, layer_meta) if isinstance(req, dict) else []
    if vcases:
        req = _with_verify_deploy(req, layer_meta)
    else:
        vcases = _deploy_verify_cases(req, ospec)
    if not isinstance(req, dict) or not req.get("op"):
        return {"op": None, "ok": False, "reasons": [f"stages.json template {req!r} names no op"]}
    op = req["op"]
    lib = available()
    if op not in lib:
        return {"op": op, "ok": False, "reasons": [f"no op template {op!r} in the library (it has {lib})"]}
    fw = (layer_meta.get("framework") or {}).get("name") if isinstance(layer_meta.get("framework"), dict) \
        else layer_meta.get("framework")
    op_params, backend, reasons = _resolve(req, fw) if version_mismatch is None else \
        _resolve(req, fw, version_mismatch)
    res = {"op": op, "dir": os.path.join(TEMPLATES, op), **version(op), "ok": False, "reasons": reasons,
           "op_params": op_params, "backend": backend, "params": {}, "estimate": {}}
    if reasons:
        return res
    P = load_params(op)
    gfx = layer_meta.get("gfx") or "gfx942"
    widths = [int(w) for w in ospec.get("widths") or [1]]
    by_w = {}
    for w in widths:
        d = P.derive(ospec, op_params, gfx=gfx, width=w)
        if not d["ok"]:
            reasons += [f"width {w}: {r}" for r in d["reasons"]]
        by_w[w] = d
    if reasons:
        return res
    by_v = {}
    if vcases:
        qa = _q_aware(P)
        for T, Q in vcases:
            d = P.derive(ospec, op_params, gfx=gfx, width=T, q_per_req=Q) if qa else \
                P.derive(ospec, op_params, gfx=gfx, width=T)
            if not d["ok"]:
                reasons += [f"target_verify width {T} (q_per_req {Q}): {r}" for r in d["reasons"]]
            by_v[(T, Q)] = d
        if reasons:
            return res
    first = by_w[widths[0]]
    base = {k: v for k, v in first["params"].items() if k != "WIDTH"}
    for w in widths[1:]:
        diff = sorted(k for k in (set(base) | set(by_w[w]["params"])) - {"WIDTH"}
                      if by_w[w]["params"].get(k) != base.get(k))
        if diff:
            reasons.append(f"the derived parameters {diff} differ between widths {widths[0]} and {w}: one "
                           f"filled copy cannot serve both")
    for (T, Q), d in by_v.items():
        diff = sorted(k for k in (set(base) | set(d["params"])) - {"WIDTH"} if d["params"].get(k) != base.get(k))
        if diff:
            reasons.append(f"the derived parameters {diff} differ between width {widths[0]} and the target_verify "
                           f"width {T} (q_per_req {Q}): one filled copy cannot serve both")
    if reasons:
        return res
    res.update(ok=True, params=first["params"], estimate={str(w): by_w[w]["estimate"] for w in widths})
    if by_v:
        res["estimate"].update({f"target_verify_w{T}_q{Q}": d["estimate"] for (T, Q), d in by_v.items()})
        res["verify_cases"] = [{"phase": "target_verify", "width": T, "q_per_req": Q} for T, Q in by_v]
    return res


def _fmt(v):
    return json.dumps(v) if isinstance(v, (dict, list, str)) else repr(v)


def write_kernel_src(op, ks, sid, params):
    """The template filled for ``params`` as stage ``sid``'s ``kernel_src`` files; returns their paths."""
    P = load_params(op)
    d = os.path.join(TEMPLATES, op)
    dev, src = _device_fn(sid), device_file(op)
    os.makedirs(ks, exist_ok=True)
    with open(os.path.join(d, src)) as fh:
        body = fh.read()
    out = [os.path.join(ks, f"{dev}.py"), os.path.join(ks, "mk_stage.py")]
    with open(out[0], "w") as fh:
        fh.write(P.fill(body, params, device_fn=dev))
    with open(os.path.join(d, "mk_stage.py")) as fh:
        entry = fh.read()
    # The one rename: the stage module and its device function (named like the file) take the stage's name.
    with open(out[1], "w") as fh:
        fh.write(re.sub(rf"\b{re.escape(src[:-3])}\b", dev, entry))
    return out


def fill(task_dir, ws, force=False):
    with open(os.path.join(task_dir, "op_spec.json")) as fh:
        ospec = json.load(fh)
    m = ospec.get("template")
    if not m:
        return {"ok": False, "problems": [f"{task_dir}/op_spec.json has no template: none was derived for this stage"]}
    if not m.get("ok"):
        return {"ok": False, "problems": [f"template {m.get('op')} does not fit this stage: {r}" for r in m["reasons"]]}
    if version(m["op"])["sha256"] != m["sha256"]:
        return {"ok": False, "problems": [f"template {m['op']} changed since the task was built ({m['sha256']} -> "
                                          f"{version(m['op'])['sha256']}): rebuild the stage (stage_scaffold.py build)"]}
    ks = os.path.join(ws, "kernel_src")
    dev = _device_fn(ospec["stage"])
    def authored(p):
        if not os.path.isfile(p):
            return False
        with open(p) as fh:
            return "raise NotImplementedError" not in fh.read()
    clash = [p for p in (os.path.join(ks, f"{dev}.py"), os.path.join(ks, "mk_stage.py")) if authored(p)]
    if clash and not force:
        return {"ok": False, "problems": [f"{clash} exist: pass --force to replace authored files"]}
    files = write_kernel_src(m["op"], ks, ospec["stage"], m["params"])
    files += vendor_runtime(ks)
    return {"ok": True, "problems": [], "template": m["op"], "version": m["version"], "sha256": m["sha256"],
            "written": files}


def vendor_runtime(ks):
    """Vendor the shared ``mk_runtime`` into ``ks`` (kernel_src); a copy that is already there gets the
    modules it lacks -- a stage task vendored before the runtime gained one a template imports
    (``mk_runtime.scratch``). Files it has are left alone (stage_gate requires them equal to the shared
    ones). Returns the paths written."""
    rt = os.path.join(ks, "mk_runtime")
    if not os.path.isdir(rt):
        shutil.copytree(RUNTIME_DIR, rt, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        return [rt]
    out = []
    for f in sorted(os.listdir(RUNTIME_DIR)):
        if f.endswith(".py") and not os.path.exists(os.path.join(rt, f)):
            shutil.copy2(os.path.join(RUNTIME_DIR, f), os.path.join(rt, f))
            out.append(os.path.join(rt, f))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    f = sub.add_parser("fill")
    f.add_argument("--task", required=True)
    f.add_argument("--workspace", required=True)
    f.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        res = {"ok": True, "templates": [{"op": op, "dir": os.path.join(TEMPLATES, op), **version(op)}
                                         for op in available()]}
    else:
        res = fill(os.path.abspath(a.task), os.path.abspath(a.workspace), a.force)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
