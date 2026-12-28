#!/usr/bin/env python3
# ported from: kernel_workflow/layer/scripts/prune_select.py @044c6464 (source, keep, compare, needs_v2, _issue,
# spec_version, main); changes: the readiness gate over OLD consumer markers (freeze_layer / verify_freeze /
# task_scaffold) is dropped (every consumer here loads the task's own hooks/prune_checkpoint.py); --task reads model /
# index / framework from meta.json and --vendor copies the selected cut to <task>/hooks/prune_checkpoint.py and records
# freeze_spec.prune = "v2" (OLD init + task_scaffold vendor). UNPINNED method tool (stdlib only).
"""Which checkpoint cut a NEW layer task vendors as ``hooks/prune_checkpoint.py``: v1 (``layer/tools/prune_checkpoint.py``,
what every OLD row but MiniMax-M3 / DeepSeek-V4-Pro layer 0 holds) or v2 (``layer/tools/prune_v2/prune_checkpoint.py``:
nested per-layer lists, MM-I11; draft-layer list lengths in K, DS-I4; stale cache links, DS-I3 / MM-I8).

v2 is chosen only when it changes something for the task's layer and framework: its K or its pruned ``config.json``
differs from v1's (SGLang's K is ``max(keep_for_layer, index + 2)``). Every other model keeps v1's bytes, v1's pruned
dir name and ``prune_version`` 1 in ``facts/checkpoint.json`` (the OLD pins).

  python3 -B layer/tools/prune_select.py --task T [--vendor]
  python3 -B layer/tools/prune_select.py --model M --index I [--framework vllm|sglang]
  python3 -B layer/tools/prune_select.py --model M --draft          # a drafter vehicle (a drafter --task: automatic)

Prints one line ``PRUNE_SELECT: {"version", "issue", "k1", "k2", "config_differs", "source"}``. ``--vendor`` copies the
selected file to ``<task>/hooks/prune_checkpoint.py`` and sets ``freeze_spec.json`` ``"prune": "v2"`` for v2 (removes
it for v1); run it before ``tools/checkpoint_fact.py`` (the pin names the cut's dir and version).

Drafter tasks (``meta.phases`` / ``meta.mt.phases`` holding a draft phase, or ``--draft``): the cut is the drafter
vehicle (``prune_checkpoint.prune(..., draft=True)``), which only v1 has. The line then carries ``"draft": true`` and
``"keep"`` (the smallest P, ``draft_keep``); v1 is selected when v2 cuts the P-layer prefix exactly as v1 does (same K
and config), else REFUSED (exit 1, nothing vendored): v2's bytes are OLD's (tests ``test_prune_v2_is_old_bytes``) and
have no draft mode; a drafter of such a model needs a ``prune_v3/``.
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V1_SOURCE = os.path.join(HERE, "prune_checkpoint.py")
V2_SOURCE = os.path.join(HERE, "prune_v2", "prune_checkpoint.py")
SPEC_KEY = "prune"
SPEC_V2 = "v2"
DRAFT_PHASES = ("draft_extend", "draft_decode")     # == judge/mt_cases.DRAFT_PHASES (a drafter task's phases)
_MODS = {}


def _load(path):
    path = os.path.abspath(path)
    if path not in _MODS:
        spec = importlib.util.spec_from_file_location(f"_prune_select_{len(_MODS)}", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MODS[path] = m
    return _MODS[path]


def v1():
    return _load(V1_SOURCE)


def v2():
    return _load(V2_SOURCE)


def source(version=1):
    """The tree file a task whose cut is ``version`` (int, or "v2") vendors as ``prune_checkpoint.py``."""
    v = str(version).lower().lstrip("v")
    return V1_SOURCE if v in ("", "1", "none") else os.path.join(HERE, f"prune_v{v}", "prune_checkpoint.py")


def keep(pc, cfg, index, framework_name=None):
    """K of layer ``index`` under cut module ``pc`` (SGLang: at least ``index + 2``)."""
    k = int(pc.keep_for_layer(cfg, int(index)))
    if str(framework_name or "vllm").strip().lower() == "sglang":
        k = max(k, int(index) + 2)
    return k


def compare(cfg, index, framework_name=None):
    """``{"k1", "k2", "config_differs"}`` of v1 vs v2 for one layer and framework."""
    p1, p2 = v1(), v2()
    k1, k2 = keep(p1, cfg, index, framework_name), keep(p2, cfg, index, framework_name)
    c1 = json.dumps(p1.prune_config(cfg, k1), indent=2)
    c2 = json.dumps(p2.prune_config(cfg, k2), indent=2)
    return {"k1": k1, "k2": k2, "config_differs": c1 != c2}


def decide(cfg, index, framework_name=None):
    c = compare(cfg, index, framework_name)
    v = 2 if (c["k1"] != c["k2"] or c["config_differs"]) else 1
    issue = None if v == 1 else ("DS-I4" if c["k1"] != c["k2"] else "MM-I11")
    return dict(c, version=v, issue=issue, source=source(v))


def is_drafter(meta):
    """A drafter task's meta: a draft phase in ``meta.phases`` or ``meta.mt.phases``."""
    meta = meta if isinstance(meta, dict) else {}
    mt = meta.get("mt") if isinstance(meta.get("mt"), dict) else {}
    phases = [p for src in (meta.get("phases"), mt.get("phases")) if isinstance(src, list) for p in src]
    return any(p in DRAFT_PHASES for p in phases if isinstance(p, str))


def decide_draft(cfg):
    """The drafter vehicle's cut: v1 at P = ``draft_keep(cfg)`` when v2 would cut that prefix identically (same K over
    layer 0, same pruned config), else ``version`` None with the refusal in ``refused``."""
    p1, p2 = v1(), v2()
    k = int(p1.draft_keep(cfg))
    k2 = int(p2.keep_for_layer(cfg, 0))
    differs = json.dumps(p1.prune_config(cfg, k), indent=2) != json.dumps(p2.prune_config(cfg, k), indent=2)
    d = {"draft": True, "keep": k, "k1": k, "k2": k2, "config_differs": differs, "version": 1, "issue": None,
         "source": source(1)}
    if k2 != k or differs:
        d.update(version=None, issue="DS-I4" if k2 != k else "MM-I11", source=None,
                 refused=f"this model needs the v2 cut (K {k} vs v2 {k2}, config differs: {differs}); v2 has no "
                         "draft mode (its bytes are OLD's): a drafter vehicle of it needs a prune_v3")
    return d


def spec_version(spec):
    """2 when a freeze spec selects v2 (``"prune": "v2"``), else 1."""
    return 2 if str((spec or {}).get(SPEC_KEY) or "").strip().lower() == SPEC_V2 else 1


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def vendor(task, d):
    """Copy the selected cut into ``<task>/hooks/prune_checkpoint.py``; record / clear ``freeze_spec.prune``."""
    hooks = os.path.join(task, "hooks")
    os.makedirs(hooks, exist_ok=True)
    shutil.copyfile(d["source"], os.path.join(hooks, "prune_checkpoint.py"))
    sp = os.path.join(task, "freeze_spec.json")
    spec = _json(sp, {}) or {}
    if d["version"] == 2:
        spec[SPEC_KEY] = SPEC_V2
    else:
        spec.pop(SPEC_KEY, None)
    with open(sp + ".tmp", "w") as fh:
        json.dump(spec, fh, indent=1)
    os.replace(sp + ".tmp", sp)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task")
    ap.add_argument("--model")
    ap.add_argument("--index", type=int)
    ap.add_argument("--framework", default=None)
    ap.add_argument("--vendor", action="store_true", help="copy the selected cut into <task>/hooks/ (needs --task)")
    ap.add_argument("--draft", action="store_true", help="the drafter vehicle's cut (a drafter --task: automatic)")
    a = ap.parse_args(argv)
    model, index, fw, draft = a.model, a.index, a.framework, a.draft
    if a.task:
        meta = _json(os.path.join(a.task, "meta.json"), {}) or {}
        model = model or meta.get("model_path")
        index = index if index is not None else meta.get("representative_index")
        fw = fw or (meta.get("regime") or {}).get("framework") or (meta.get("framework") or {}).get("name")
        draft = draft or is_drafter(meta)
    if not model or (index is None and not draft) or (a.vendor and not a.task):
        ap.error("--task T (or --model M --index I, or --model M --draft); --vendor needs --task")
    with open(os.path.join(model, "config.json")) as fh:
        cfg = json.load(fh)
    if draft:
        d = decide_draft(cfg)
        if d["version"] is None:
            print("PRUNE_SELECT: REFUSED " + json.dumps(d))
            return 1
    else:
        d = decide(cfg, index, fw or "vllm")
    if a.vendor:
        vendor(os.path.abspath(a.task), d)
    print("PRUNE_SELECT: " + json.dumps(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
