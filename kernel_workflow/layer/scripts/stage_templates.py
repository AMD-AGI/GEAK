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
TEMPLATES = os.path.join(os.path.dirname(HERE), "knowledge", "op_templates")
TEMPLATE_FILES = ("template.md", "params.py", "op_model.py", "provenance.json")
RUNTIME_DIR = os.path.join(os.path.dirname(HERE), "runtime", "mk_runtime")
HEADING = "\n## Op template"
RULE = "The op template section of the authoring file names a template derived for this stage; start from it."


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
    fw, _, name = backend.rpartition("/")
    fw = fw or framework or "vllm"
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
    vm = next((e for e in version_mismatch or [] if isinstance(e, dict) and e.get("table") == info["backend"]
               and e.get("op") == op), None)
    if vm is not None:
        info["version_mismatch"] = {k: vm.get(k) for k in ("table", "framework", "packages") if k in vm}
        for k in got:
            if k not in explicit and k not in info["unverified"]:
                info["unverified"][k] = ["version_mismatch"]
    got.update(explicit)
    return got, info, reasons


def match(st, ospec, layer_meta, version_mismatch=None):
    """The stage's template, derived; None when the stage did not ask for one. ``version_mismatch``: the
    draft report's V1 list (None: as before)."""
    req = st.get("template")
    if not req:
        return None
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
    first = by_w[widths[0]]
    base = {k: v for k, v in first["params"].items() if k != "WIDTH"}
    for w in widths[1:]:
        diff = sorted(k for k in (set(base) | set(by_w[w]["params"])) - {"WIDTH"}
                      if by_w[w]["params"].get(k) != base.get(k))
        if diff:
            reasons.append(f"the derived parameters {diff} differ between widths {widths[0]} and {w}: one "
                           f"filled copy cannot serve both")
    if reasons:
        return res
    res.update(ok=True, params=first["params"], estimate={str(w): by_w[w]["estimate"] for w in widths})
    return res


def _fmt(v):
    return json.dumps(v) if isinstance(v, (dict, list, str)) else repr(v)


# Op-kind words in a stage id / native_op -> the library template that does the same kind of work.
_KIND_WORDS = (
    (r"rope|rotary", "rope_kv"),
    (r"attn|attention", "decode_attention"),
    (r"router|topk|top_k", "router_topk"),
    (r"expert|moe", "moe_experts"),
    (r"norm", "rmsnorm"),
    (r"proj|linear|gemm|gemv|gate_up|down|absorb", "linear"),
)


def reference_ops(st, m=None):
    """Library templates worth reading for a stage that has no fitting template: the stage's
    ``reference_templates``, a requested template that refused it, else ops guessed from the
    op-kind words of its id / native_op. Never a fill, only a reading list."""
    lib = set(available())
    out = []
    for op in (st.get("reference_templates") or []):
        if op in lib and op not in out:
            out.append(op)
    if m is not None and not m.get("ok") and m.get("op") in lib and m["op"] not in out:
        out.insert(0, m["op"])
    if not out:
        text = f"{st.get('id', '')} {st.get('native_op', '')}".lower()
        for pat, op in _KIND_WORDS:
            if op in lib and op not in out and re.search(pat, text):
                out.append(op)
    return out


def _reference_text(refs):
    if not refs:
        return ""
    lines = ["", "Reference templates for this stage (read, do not `fill`):", ""]
    for op in refs:
        d = os.path.join(TEMPLATES, op)
        try:
            src = device_file(op)
        except (OSError, ValueError):
            src = "stage_<op>.py"
        lines.append(f"- `{op}`: `{d}/template.md` (what it covers), `{d}/{src}` (device code)")
    lines += ["", "Copy what carries over (port loads / stores and hand-off waits, the MFMA / GEMV tiling, "
              "the reduction and epilogue idioms, the fp8 dequant pattern) and set every parameter by hand "
              "from this stage's op_spec and native sources. Numerics switches come from this stage's "
              "reference, never from a template default. Name the template you borrowed from in your notes.",
              "", "Keep the template's parallel decomposition too (how work splits into tasks across the "
              "blocks: columns / heads / experts / K or sequence segments): every block of the slot and every "
              "wave in it must have work. A stage that runs on one block, or on far fewer tasks than blocks, "
              "is correct but not acceptable; split the reduction when the output alone is too small.", ""]
    return "\n".join(lines)


def _version_line(vm, keys):
    """The AUTHORING line of a backend table the draft found not aligned with this task (V1)."""
    f = vm.get("framework") or {}
    off = [p for p in vm.get("packages") or [] if p.get("verdict") != "aligned"]
    read = f"{f.get('table_commit') or '?'}" + "".join(f", {p.get('package')} {p.get('table')}" for p in off)
    runs = (f"src_commit {str(f.get('task_src_commit') or 'unrecorded')[:12]} ({f.get('task_version') or '?'})"
            + "".join(f", {p.get('package')} {p.get('task') or p.get('task_commit') or 'unknown'}" for p in off))
    return (f"- version_mismatch: the backend table `{vm.get('table')}` was read at {read}; this task runs {runs}. "
            "Every table-derived op_param is unverified for these versions"
            + (": " + ", ".join(f"`{k}`" for k in keys) if keys else "")
            + ". Values the Contract fitted (contract_stage.py fit-params) or gave are explicit and not listed. "
            "If the unittest fails on numerics, suspect these first and say so in your report.")


def authoring(m, task_dir, refs=None):
    """The AUTHORING.md section for a match (None: the stage asked for no template). ``refs``: the
    templates to read as a reference when none fits (:func:`reference_ops`)."""
    if m is None:
        lib = ", ".join(f"`{op}`" for op in available()) or "(none)"
        return (HEADING + "s\n\nNo op template was derived for this stage. The library "
                f"(`{TEMPLATES}`) has {lib}; each `template.md` says what it covers. Reading one that is "
                "close is allowed; the gate judges what you write either way.\n" + _reference_text(refs))
    if not m["ok"]:
        why = "\n".join(f"- {r}" for r in m["reasons"])
        return (HEADING + f" `{m['op']}` was requested but does not fit\n\n"
                "The Contract asked for it (`stages.json` `template`), and the template refuses this stage:\n\n"
                f"{why}\n\nDo not `fill` it; write the stage yourself, using the template as a reference "
                "for everything the reasons do not touch. The reasons are facts about the stage or the "
                "backend, not about your kernel: do not work around a rejected numerics switch.\n"
                + _reference_text(refs or [m["op"]]))
    params = ", ".join(f"`{k}={_fmt(v)}`" for k, v in m["params"].items())
    b = m.get("backend") or {}
    src = f"resolved from the backend table `{b['backend']}`" if b else "given by the Contract"
    weak = b.get("unverified") or {}
    vm = b.get("version_mismatch")
    vm_keys = sorted(k for k, v in weak.items() if v == ["version_mismatch"]) if vm else []
    # the version line names every table-derived (non-explicit) key: the source_read ones too
    vm_all = sorted(weak) if vm else []
    weak = {k: v for k, v in weak.items() if k not in vm_keys}
    lines = [HEADING + f" `{m['op']}` fits this stage", "",
             f"`{m['dir']}/` (version {m['version']}, code {m['sha256']}). Read its `template.md` first. "
             "The Contract asked for it (`stages.json` `template`) and its `params.derive` accepts this "
             "stage at every width with:", "",
             f"- parameters: {params}",
             f"- op_params ({src}): " + ", ".join(f"`{k}={_fmt(v)}`" for k, v in m["op_params"].items())]
    if weak:
        lines.append("- resting only on facts read from source, never checked against a capture: "
                     + ", ".join(f"`{k}`" for k in sorted(weak))
                     + ". If the unittest fails on numerics, suspect these first and say so in your report.")
    if vm:
        lines.append(_version_line(vm, vm_all))
    if b.get("overridden"):
        lines.append(f"- the Contract overrode the table on: {json.dumps(b['overridden'])}")
    lines += ["", "Start from it:", "", "```",
              f"python3 {os.path.abspath(__file__)} fill --task {task_dir} --workspace $WORKSPACE", "```", "",
              "writes the template's device function into `kernel_src/` with its parameter block filled and "
              "renamed to this stage's, its `mk_stage.py` and `mk_runtime/`. Then run the unittest as below. "
              "Change the code where the stage needs it; it is judged like any candidate, against this "
              "stage's float64 reference. Name the template, its version and what you changed in your notes.", ""]
    return "\n".join(lines)


def with_section(text, section):
    """``text`` (an AUTHORING.md) with its op-template section replaced by ``section``."""
    if HEADING in text:
        head, rest = text.split(HEADING, 1)
        nxt = rest.find("\n## ")
        return head + section + (rest[nxt:] if nxt >= 0 else "")
    at = text.find("\n## Write exactly these files")
    return text[:at] + section + text[at:] if at >= 0 else text + section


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
