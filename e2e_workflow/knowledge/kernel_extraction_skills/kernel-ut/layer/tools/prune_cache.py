#!/usr/bin/env python3
"""The prune cache (``MK_PRUNE_CACHE``) of layer tasks: stale entries and rebuilding a task's pinned cut (DS-I3 / MM-I8).
Not vendored; stdlib only.

A task's pruned dir is never stored: every path recomputes ``<cache>/<model>_L<K>_<cache_key>`` from the TASK's
vendored ``prefix_live.py`` (+ ``prefix_live_sglang.py``) and ``prune_checkpoint.py`` (v1 or v2, ``prune_select``).
So everything here loads the task's own copies by path, never this tree's: a v2 task is never resolved or rebuilt
with v1 (the frozen messages' "run ``prefix_live*.py checkpoint --task <task>``" builds the v1 name when the
scripts-dir copy is run).

A cache entry may be a symlink (seeded from another workspace's cache). The frozen v1 ``prune()``
(``scripts/prune_checkpoint.py:212-225``) treats a link whose target lost its ``.prune_done.json`` as "no cache",
rebuilds into ``<out>.tmp-<pid>`` and then ``os.rename`` onto the link raises ``NotADirectoryError`` (``shutil.rmtree``
silently refuses a symlink); ``pruned_model(build=False)`` reports ``PrefixError: no pruned checkpoint <out>``.
``preflight`` removes such a link (never its target) before the capture prunes; v2 ``prune()`` does the same itself.

    prune_cache.py explain --task T             the task's expected pruned dir and its state
    prune_cache.py scan [--cache-dir D] [--unlink-stale]
                                                 every symlink / unfinished entry of the cache (``--unlink-stale``:
                                                 remove the symlinks whose target holds no .prune_done.json)
    prune_cache.py rebuild --task T             preflight, the TASK's ``pruned_model(meta, build=True)``, then
                                                 ``check_checkpoint(full=True)`` against facts/checkpoint.json
                                                 (exit 0 only when the rebuilt cut reproduces the pin)

Python: ``preflight(task, pm=None, sglang=None, engine=None)`` (freeze_layer capture), ``expected(task)``,
``explain(out)``, ``scan(cache_dir)``, ``rebuild(task)``, ``task_modules(task, sglang)``. An SGLang task holding the
sgl track's ``prefix_live_sglang_r1.py`` is resolved through it (its K: DS-I9's speculative minimum).

A drafter task (a draft phase in its meta, ``prune_select.is_drafter``) is REFUSED by ``explain`` / ``rebuild``
(``draft_problem``): its vehicle is the drafter cut (``prune_checkpoint.prune(..., draft=True)``), which the task's
``prefix_live*.py`` (proven bytes, target prefix only) does not name; resolving it with them would name a target cut.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DONE = ".prune_done.json"
_MODS = {}


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _task_file(task, fname):
    """The task's vendored ``fname``: ``<task>/hooks/<fname>`` (the new layout, D-1), else ``<task>/<fname>`` (an OLD
    task vendored every file flat)."""
    task = os.path.abspath(task)
    h = os.path.join(task, "hooks", fname)
    return h if os.path.isfile(h) else os.path.join(task, fname)


def _load_task_file(task, name):
    """``<task>/[hooks/]<name>.py`` by path, under a private name, once per file content (a re-vendored task gets its
    new copy; the task's frozen module loads its own siblings -- prune_checkpoint, prefix_live -- from its own dir)."""
    path = _task_file(task, f"{name}.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path}: the task has no vendored {name}.py")
    with open(path, "rb") as fh:
        key = (path, hashlib.sha256(fh.read()).hexdigest())
    if key not in _MODS:
        tag = hashlib.sha256(repr(key).encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(f"_prune_cache_{name}_{tag}", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MODS[key] = m
    return _MODS[key]


def _fw_name(d):
    d = d if isinstance(d, dict) else {}
    fw = d.get("framework")
    return (d.get("regime") or {}).get("framework") or (fw.get("name") if isinstance(fw, dict) else fw) or None


def _is_sglang(task, meta=None):
    """The task's framework is SGLang: meta (regime.framework / framework.name), else meta.json, else freeze_spec.json
    (OLD ``frameworks.name_of``; default vLLM)."""
    for d in (meta, _json(os.path.join(task, "meta.json")), _json(os.path.join(task, "freeze_spec.json"))):
        name = _fw_name(d)
        if name:
            return str(name).lower() == "sglang"
    return False


def task_modules(task, sglang=None):
    """``(prefix_live, prefix_live_sglang or None)``: the TASK's vendored copies, loaded by path. ``sglang`` None: the
    task's framework (meta.json, else freeze_spec.json)."""
    if sglang is None:
        sglang = _is_sglang(task)
    pl = _load_task_file(task, "prefix_live")
    return pl, (_load_task_file(task, "prefix_live_sglang") if sglang else None)


def vendored_cut_version(task):
    """``VERSION`` of the task's vendored ``prune_checkpoint.py`` read as source (ast; never imported), None when the
    task has none or it states no integer ``VERSION``."""
    import ast
    try:
        with open(_task_file(task, "prune_checkpoint.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "VERSION" for t in node.targets) \
                and isinstance(node.value, ast.Constant) and type(node.value.value) is int:
            return node.value.value
    return None


def cut_version_problem(task, spec=None):
    """hand-merge review F2: the refusal text when the task's freeze spec (``spec``, else its freeze_spec.json) selects
    the v2 checkpoint cut (``"prune": "v2"``) but the task's vendored ``prune_checkpoint.py`` is not v2 (a task
    scaffolded before the spec said v2, or the file replaced): its prefix_live would cut and pin with v1 under a v2
    spec (MM-I11 / DS-I4 back). None otherwise (every v1 task: nothing read but the spec)."""
    task = os.path.abspath(task)
    specs = [spec] if spec is not None else []
    specs.append(_json(os.path.join(task, "freeze_spec.json"), {}))
    if not any(str((s if isinstance(s, dict) else {}).get("prune") or "").strip().lower() == "v2" for s in specs):
        return None
    v = vendored_cut_version(task)
    if isinstance(v, int) and v >= 2:
        return None
    what = "no prune_checkpoint.py" if not os.path.isfile(_task_file(task, "prune_checkpoint.py")) else \
        f"prune_checkpoint.py VERSION {v!r}"
    return (f"{task}: freeze_spec.json selects the v2 checkpoint cut (\"prune\": \"v2\") but the task's vendored "
            f"{what} is not the v2 cut: its modules would cut it with v1 (MM-I11 / DS-I4); re-run scaffold "
            "(freeze_layer run --from scaffold, or task_scaffold vendor) before the capture / rebuild")


def _pm(task, pm=None):
    """The (partial) meta ``pruned_model`` needs: ``pm``, else the task's meta.json, else its freeze_spec.json's
    ``model`` / ``index`` (the capture runs before the meta exists)."""
    if pm:
        return pm
    meta = _json(os.path.join(task, "meta.json"))
    if isinstance(meta, dict) and meta.get("model_path"):
        return meta
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    if spec.get("model") is None or spec.get("index") is None:
        raise ValueError(f"{task}: neither meta.json (model_path) nor freeze_spec.json (model, index)")
    return {"model_path": spec["model"], "representative_index": int(spec["index"])}


SGL_R1 = "prefix_live_sglang_r1"     # the sgl track's r1 generator (notes/cross_sgl.md): raises an SGLang task's K


def _r1_of(task, sglang):
    """The task's vendored ``prefix_live_sglang_r1.py`` (an SGLang task with the sgl_fix r1 harness), else None. An OLD
    task holds it flat; a new-layout task carries the whole hooks/ package, so there ``meta.sgl_fix`` (generation r1)
    decides."""
    if not sglang:
        return None
    if os.path.isfile(os.path.join(task, f"{SGL_R1}.py")):
        return _load_task_file(task, SGL_R1)
    fix = (_json(os.path.join(task, "meta.json"), {}) or {}).get("sgl_fix")
    if isinstance(fix, dict) and fix.get("generation") == "r1" and \
            os.path.isfile(os.path.join(task, "hooks", f"{SGL_R1}.py")):
        return _load_task_file(task, SGL_R1)
    return None


def draft_problem(task, meta=None):
    """The refusal text for a drafter task (its meta, else meta.json, holds a draft phase), else None."""
    sel = _prune_select()
    for d in (meta, _json(os.path.join(task, "meta.json"))):
        if sel.is_drafter(d):
            return (f"{task}: a drafter task; its vehicle is the drafter cut (prune_checkpoint.prune(..., draft=True), "
                    "P layers + the draft layer), which the task's prefix_live*.py do not resolve (they name the "
                    "target prefix cut); the drafter harness owns that path")
    return None


def _prune_select():
    path = os.path.join(HERE, "prune_select.py")
    if path not in _MODS:
        spec = importlib.util.spec_from_file_location("_prune_cache_prune_select", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MODS[path] = m
    return _MODS[path]


def _engine(meta, engine=None):
    return dict(engine) if engine is not None else dict(((meta or {}).get("regime") or {}).get("engine") or {})


def expected(task, pm=None, sglang=None, engine=None):
    """``(out, k)``: the pruned dir the task's own modules name for it (the frozen formula of
    ``prefix_live.pruned_model`` / ``prefix_live_sglang.pruned_model``; an SGLang r1 task: its
    ``prefix_live_sglang_r1.keep_layers``, which raises K for a DSPARK / DFLASH deployment, ``engine`` = the deployed
    engine kwargs, default ``meta.regime.engine``), under ``MK_PRUNE_CACHE``."""
    task = os.path.abspath(task)
    meta = _pm(task, pm)
    why = draft_problem(task, meta)
    if why:
        raise ValueError(f"prune_cache: {why}")
    if sglang is None:
        sglang = _is_sglang(task, meta if meta.get("framework") or meta.get("regime") else None)
    pl, pls = task_modules(task, sglang)
    pc = pl._load("prune_checkpoint")
    model = os.path.abspath(meta["model_path"])
    cfg = _json(os.path.join(model, "config.json"))
    if cfg is None:
        raise ValueError(f"{model}: no config.json")
    layer = pl.layer_of(meta)
    r1 = _r1_of(task, sglang)
    if r1 is not None:
        k = int(r1.keep_layers(cfg, layer, engine=_engine(meta, engine), task_dir=task))
    else:
        k = pls.keep_layers(cfg, layer) if pls is not None else pc.keep_for_layer(cfg, layer)
    name = f"{os.path.basename(model.rstrip('/'))}_L{k}_{pc.cache_key(model, k, False)}"
    return os.path.join(pl.prune_cache_dir(), name), k


def state(out):
    """``ok`` (a dir, or a link to one, holding .prune_done.json), ``missing``, ``dangling_link`` (target absent),
    ``link_not_done`` (target without .prune_done.json), ``not_done`` (a real dir without it: an interrupted build),
    ``stray_file``."""
    if os.path.islink(out):
        if not os.path.exists(out):
            return "dangling_link"
        return "ok" if os.path.isfile(os.path.join(out, DONE)) else "link_not_done"
    if not os.path.lexists(out):
        return "missing"
    if not os.path.isdir(out):
        return "stray_file"
    return "ok" if os.path.isfile(os.path.join(out, DONE)) else "not_done"


def explain(out):
    """One line on why a pruned dir cannot be served (diagnostics; verify_freeze / freeze_doctor)."""
    st = state(out)
    target = os.readlink(out) if os.path.islink(out) else None
    return {
        "ok": f"{out}: a finished prune" + (f" (symlink to {target})" if target else ""),
        "missing": f"{out}: missing (never built under this MK_PRUNE_CACHE, or removed)",
        "dangling_link": f"{out}: dangling symlink -> {target} (target missing; another workspace's cache was cleaned)",
        "link_not_done": f"{out}: symlink to {target} without {DONE} (unfinished or abandoned there)",
        "not_done": f"{out}: a dir without {DONE} (an interrupted build)",
        "stray_file": f"{out}: a file, not a pruned dir",
    }[st]


def clear(out, log=sys.stderr):
    """Remove a stale entry at ``out``: a symlink whose target holds no .prune_done.json (the target is never touched)
    or a stray file. A real dir and a link to a finished prune stay. Returns a note or None."""
    st = state(out)
    if st in ("dangling_link", "link_not_done", "stray_file"):
        note = explain(out)
        try:
            os.unlink(out)          # never a dir: a real dir another process renamed in meanwhile raises, untouched
        except FileNotFoundError:   # another capture removed it first
            note = f"stale prune-cache entry already removed by another process: {note}"
            log.write(f"[prune_cache] {note}\n")
            return note
        note = f"removed stale prune-cache entry: {note}"
        log.write(f"[prune_cache] {note}\n")
        return note
    return None


def preflight(task, pm=None, sglang=None, log=sys.stderr, engine=None):
    """Before the capture prunes (``freeze_layer._prefix_capture``): remove a stale entry at the task's expected pruned
    dir (``clear``), so the frozen v1 ``prune()`` builds a real dir there instead of failing on the rename. Returns the
    note, or None (nothing stale, or the name cannot be computed: ``pruned_model`` then reports the real problem).
    ``engine``: an SGLang r1 task's deployed engine kwargs before its meta has a regime (``expected``)."""
    try:
        out, _k = expected(task, pm=pm, sglang=sglang, engine=engine)
    except Exception:  # noqa: BLE001
        return None
    try:
        return clear(out, log=log)
    except OSError as exc:  # a concurrent capture changed the entry: the locked prune() decides, never raise here
        note = f"prune-cache preflight of {out} skipped: {exc!r}"
        log.write(f"[prune_cache] {note}\n")
        return note


def scan(cache_dir, unlink_stale=False, log=sys.stderr):
    """``[{name, state, target, removed}]`` of every entry of ``cache_dir`` that is a symlink or not finished (lock /
    tmp files skipped). ``unlink_stale``: remove the symlinks without a finished target and stray files (``clear``)."""
    out = []
    try:
        names = sorted(os.listdir(cache_dir))
    except OSError:
        return out
    for n in names:
        if n.startswith(".") or ".tmp-" in n:
            continue
        p = os.path.join(cache_dir, n)
        st = state(p)
        if st == "ok" and not os.path.islink(p):
            continue
        rec = {"name": n, "state": st, "target": os.readlink(p) if os.path.islink(p) else None, "removed": False}
        if unlink_stale and st in ("dangling_link", "link_not_done", "stray_file"):
            rec["removed"] = bool(clear(p, log=log))
        out.append(rec)
    return out


def rebuild(task, log=sys.stderr):
    """Rebuild a frozen task's pinned cut with the TASK's own modules: preflight, ``pruned_model(meta, build=True)``,
    ``check_checkpoint(task, meta, dir, full=True)``. ``{model_dir, k, note, problems, modules}``; ``problems`` [] =
    the rebuild reproduces facts/checkpoint.json (the build is deterministic: same source, same code, same bytes)."""
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"))
    if not isinstance(meta, dict) or not meta.get("model_path"):
        raise ValueError(f"{task}: no meta.json with model_path (a frozen task; before the capture use freeze_layer run)")
    sglang = _is_sglang(task, meta)
    why = draft_problem(task, meta) or cut_version_problem(task)
    if why:
        raise ValueError(f"prune_cache rebuild: {why}")
    pl, pls = task_modules(task, sglang)
    note = preflight(task, pm=meta, sglang=sglang, log=log)
    r1 = _r1_of(task, sglang)
    if r1 is not None:      # the r1 K (meta.regime.engine), as the r1 rank and verify resolve it
        model_dir, k = r1.pruned_model(meta, build=True, task_dir=task)
    else:
        model_dir, k = (pls or pl).pruned_model(meta, build=True)
    problems = pl.check_checkpoint(task, meta, model_dir, full=True)
    if not os.path.isfile(os.path.join(task, "facts", "checkpoint.json")):
        problems = ["no facts/checkpoint.json (nothing to reproduce)"] + list(problems)
    mods = [pl.__file__] + ([pls.__file__] if pls else []) + ([r1.__file__] if r1 is not None else []) + \
        [pl._load("prune_checkpoint").__file__]
    return {"model_dir": model_dir, "k": k, "note": note, "problems": problems, "modules": mods}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("explain")
    p.add_argument("--task", required=True)
    p = sub.add_parser("scan")
    p.add_argument("--cache-dir", default=os.environ.get("MK_PRUNE_CACHE", os.path.expanduser("~/.cache/mk_pruned")))
    p.add_argument("--unlink-stale", action="store_true")
    p = sub.add_parser("rebuild")
    p.add_argument("--task", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "explain":
        out, k = expected(a.task)
        print(json.dumps({"pruned_dir": out, "keep_layers": k, "state": state(out), "explain": explain(out)}))
        return 0
    if a.cmd == "scan":
        recs = scan(a.cache_dir, unlink_stale=a.unlink_stale)
        for r in recs:
            print(json.dumps(r))
        return 0
    r = rebuild(a.task)
    print(json.dumps(r, indent=1))
    return 0 if not r["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
