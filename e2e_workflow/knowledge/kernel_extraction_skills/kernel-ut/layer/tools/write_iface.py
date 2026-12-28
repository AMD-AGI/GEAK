#!/usr/bin/env python3
"""Write <task>/run/layer_iface.json (mk.layer_iface/1) for a NEW task from its meta.json + facts/*.json
(UNPINNED method helper; same derivation as port_old_task_iface.derive_iface, whose facts schema the new tasks keep).

  python3 -B layer/tools/write_iface.py --task T [--cfg <model>/config.json] [--allow-no-controls]

Run it AFTER the task controls exist: ``iface.norms`` / ``attention_sink`` / ``attn_output_gate`` are derived from
``controls/controls.json`` (MKUT8 T11: a first pass on an empty controls/ recorded ``norms: 0``, which drops the
family's required ``norm`` category). An empty / missing controls.json is refused (exit 2) unless
``--allow-no-controls`` (a layer with no task control at all: say why in REPORT.md).

Deploy refusals this tool cannot evaluate are written with ``holds: null`` and ``evidence: "TODO"``: J-F0 fails until
you evaluate each one yourself and record ``holds: false`` with real evidence (never "carried"). Review every field;
the judge validates the instance against the family (resolve_instance, J-F0..J-F10).
"""
import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import port_old_task_iface as P  # noqa: E402


def served_prefix(task, meta, derived=""):
    """``layer.prefix``: the one derived from a cache key that ends with its path (port_old_task_iface), else the
    scaffold's ``freeze_spec.prefix`` (the served prefix, layer-ut.md 1.4), else the ``...layers.<index>`` head of a
    facts/kv.json cache key (MKUT8: SGLang keys are module paths, MiniMax-M3's key path is not the module path, so
    the derivation alone gave "")."""
    if derived:
        return derived
    try:
        with open(os.path.join(task, "freeze_spec.json")) as fh:
            p = (json.load(fh) or {}).get("prefix")
    except (OSError, ValueError):
        p = None
    if isinstance(p, str) and p:
        return p
    try:
        with open(os.path.join(task, "facts", "kv.json")) as fh:
            caches = (json.load(fh) or {}).get("caches") or []
    except (OSError, ValueError):
        caches = []
    idx = meta.get("representative_index")
    for c in caches:
        m = re.match(r"^(.*?\blayers\.%s)(?:\.|$)" % re.escape(str(idx)), str(c.get("key") or ""))
        if m:
            return m.group(1)
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--cfg", help="model config.json (default: <meta.model_path>/config.json)")
    ap.add_argument("--allow-no-controls", action="store_true", help="write it although controls/ holds none")
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    try:
        with open(os.path.join(task, "controls", "controls.json")) as fh:
            ctl = json.load(fh)
    except (OSError, ValueError):
        ctl = None
    if not ctl and not a.allow_no_controls:
        print("WRITE_IFACE: REFUSED controls/controls.json is empty or missing: the instance's norms / attention_sink "
              "/ attn_output_gate are derived from the task controls (a first pass records norms 0 and drops the "
              "family's norm category). Render the controls first (layer/tools/plan_controls.py --task T --ref ...), "
              "then rerun; --allow-no-controls only for a layer with no task control")
        return 2
    F = P.family_module()
    fam_path = os.path.join(task, "run", "family.json")
    fam = json.load(open(fam_path))
    fam_sha = hashlib.sha256(open(fam_path, "rb").read()).hexdigest()
    meta = json.load(open(os.path.join(task, "meta.json")))
    cfg_path = a.cfg or os.path.join(meta.get("model_path") or "", "config.json")
    cfg = json.load(open(cfg_path)) if os.path.isfile(cfg_path) else None
    iface, _, notes = P.derive_iface(task, fam, fam_sha, cfg)
    iface["layer"]["prefix"] = served_prefix(task, meta, iface["layer"].get("prefix"))
    for r in iface["refusals_checked"]:
        if str(r.get("evidence", "")).startswith("carried"):
            r["holds"], r["evidence"] = None, "TODO: evaluate this deploy refusal on the real deployment"
    iface["_port"] = {"tool": "layer/tools/write_iface.py", "notes": notes}
    out = os.path.join(task, "run", "layer_iface.json")
    with open(out + ".tmp", "w") as fh:
        json.dump(iface, fh, indent=1)
    os.replace(out + ".tmp", out)
    todo = [r["why"] for r in iface["refusals_checked"] if r.get("holds") is None]
    probs = F.resolve_instance(fam, iface)
    print(f"WROTE {out}; refusals to evaluate: {todo or 'none'}; resolve_instance: {probs or 'ok'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
