#!/usr/bin/env python3
"""The reference sources one role may read for one target model.

    reference_filter.py --config MODEL/config.json [--layer-class module:Class ...] [--role stage_author] \
        [--framework vllm] [--root FLYDSL_SRC=/path ...] [--sources knowledge/reference_sources.json] [--out F]

Reads ``knowledge/reference_sources.json`` and prints (and with ``--out`` writes) JSON:
  target {architectures, model_type, modules, tokens}, role, framework,
  sources [{id, category, paths (resolved when the root is given), missing, note}],
  excluded [{id, reason}].

A source is dropped when its ``models`` match the target, whatever its category: an architecture in
the config's ``architectures``, a family equal to a target token, or a module that is (a prefix of)
the module of a ``--layer-class``. Tokens are the architectures without their head suffix
(``ForCausalLM``, ``ForConditionalGeneration``, ...), ``model_type`` and the layer module's model
package (the name after ``models.``), lowercased with everything but letters and digits removed (``kimi_k3`` == ``KimiK3``). It is
also dropped when its category is not given to ``--role`` or its framework is not ``--framework``.
An ``other_model_monokernel`` source must name the models it covers; ``validate`` rejects one that
does not, since it could be the target's own.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# ported from OLD kernel_workflow/layer/scripts/reference_filter.py @044c6464; path: LA/knowledge (Module B)
DEFAULT_SOURCES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "knowledge", "reference_sources.json")
_HEADS = ("ForConditionalGeneration", "ForCausalLM", "MTPModel", "LMHeadModel", "Model", "MTP")
_MODEL_KEYS = ("architectures", "families", "modules")


def norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _strip_head(arch):
    for h in _HEADS:
        if arch.endswith(h) and len(arch) > len(h):
            return arch[:-len(h)]
    return arch


def _model_package(module):
    parts = module.split(".")
    return parts[parts.index("models") + 1] if "models" in parts[:-1] else parts[-1]


def _sub_configs(cfg):
    return [cfg] + [cfg[k] for k in ("text_config", "language_config", "llm_config") if isinstance(cfg.get(k), dict)]


def target_identity(cfg, layer_classes=()):
    archs, types = [], []
    for d in _sub_configs(cfg):
        archs += [a for a in d.get("architectures") or [] if a not in archs]
        if d.get("model_type") and d["model_type"] not in types:
            types.append(d["model_type"])
    modules = []
    for lc in layer_classes:
        mod = lc.partition(":")[0]
        if mod and mod not in modules:
            modules.append(mod)
    tokens = {norm(_strip_head(a)) for a in archs} | {norm(t) for t in types}
    tokens |= {norm(_model_package(m)) for m in modules}
    return {"architectures": archs, "model_type": types[0] if types else "", "modules": modules,
            "tokens": sorted(t for t in tokens if t)}


def match_reason(models, target):
    """Why ``models`` (a source's coverage) is the target, or ''."""
    for a in models.get("architectures") or []:
        if a in target["architectures"]:
            return f"covers architecture {a}"
    for f in models.get("families") or []:
        if norm(f) in target["tokens"]:
            return f"covers model family {f}"
    for m in models.get("modules") or []:
        for t in target["modules"]:
            if t == m or t.startswith(m + "."):
                return f"covers module {m} (layer class module {t})"
    return ""


def validate(table):
    errs = []
    cats, roles = table.get("categories") or {}, table.get("roles") or []
    roots = table.get("roots") or {}
    for c, spec in cats.items():
        bad = [r for r in spec.get("roles") or [] if r not in roles]
        if bad:
            errs.append(f"category {c}: unknown roles {bad}")
    seen = set()
    for s in table.get("sources") or []:
        sid = s.get("id")
        if not sid or sid in seen:
            errs.append(f"source {sid!r}: missing or duplicate id")
        seen.add(sid)
        if s.get("category") not in cats:
            errs.append(f"source {sid}: unknown category {s.get('category')!r}")
        if s.get("root") not in roots:
            errs.append(f"source {sid}: unknown root {s.get('root')!r}")
        if not s.get("paths"):
            errs.append(f"source {sid}: no paths")
        models = s.get("models")
        if not isinstance(models, dict) or set(models) - set(_MODEL_KEYS):
            errs.append(f"source {sid}: models must be a dict of {list(_MODEL_KEYS)}")
        elif s.get("category") == "other_model_monokernel" and not any(models.get(k) for k in _MODEL_KEYS):
            errs.append(f"source {sid}: an other_model_monokernel source must name the models it covers")
    return errs


def select(table, target, *, role=None, framework=None, roots=None):
    roots = roots or {}
    cats = table["categories"]
    kept, dropped = [], []
    for s in table["sources"]:
        why = match_reason(s.get("models") or {}, target)
        if why:
            dropped.append({"id": s["id"], "reason": f"target model: {why}"})
            continue
        if role and role not in cats[s["category"]].get("roles", []):
            dropped.append({"id": s["id"], "reason": f"category {s['category']} is not given to {role}"})
            continue
        if framework and s.get("framework") and s["framework"] != framework:
            dropped.append({"id": s["id"], "reason": f"framework {s['framework']}, not {framework}"})
            continue
        base = roots.get(s["root"])
        paths = [os.path.join(base, p) for p in s["paths"]] if base else [f"${s['root']}/{p}" for p in s["paths"]]
        out = {"id": s["id"], "category": s["category"], "paths": paths,
               "missing": [p for p in paths if base and not os.path.exists(p)]}
        for k in ("commit", "note"):
            if s.get(k):
                out[k] = s[k]
        kept.append(out)
    return kept, dropped


def _roots(items):
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep:
            raise SystemExit(f"--root wants NAME=PATH, got {it!r}")
        out[k] = os.path.abspath(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the target model's config.json")
    ap.add_argument("--layer-class", action="append", default=[], help="module:Class from Freeze (repeat)")
    ap.add_argument("--role", default="", help="contract | stage_author | optimize (default: all)")
    ap.add_argument("--framework", default="")
    ap.add_argument("--root", action="append", default=[], help="NAME=PATH for a root of the table (repeat)")
    ap.add_argument("--sources", default=DEFAULT_SOURCES)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    with open(a.sources) as fh:
        table = json.load(fh)
    errs = validate(table)
    if errs:
        raise SystemExit("reference_sources.json: " + "; ".join(errs))
    if a.role and a.role not in table["roles"]:
        raise SystemExit(f"--role {a.role!r}: not one of {table['roles']}")
    with open(a.config) as fh:
        target = target_identity(json.load(fh), a.layer_class)
    kept, dropped = select(table, target, role=a.role or None, framework=a.framework or None,
                           roots=_roots(a.root))
    out = {"target": target, "role": a.role or "all", "framework": a.framework or "any",
           "sources": kept, "excluded": dropped}
    if a.out:
        tmp = a.out + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(out, fh, indent=2)
        os.replace(tmp, a.out)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
