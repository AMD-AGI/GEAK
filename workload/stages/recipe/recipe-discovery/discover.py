#!/usr/bin/env python3
"""List the environment switches and launch options installed code reads, against a recipe.

Static scan only: no import, no GPU, no network. Patterns and hints come from arguments.

  discover.py --source /sgl-workspace/sglang/python/sglang --source /sgl-workspace/aiter/aiter \
      --help-text launch_server.help --recipe config.yaml --hint aiter --hint gfx95 --hint qwen -o OUT_DIR

Writes OUT_DIR/candidates.json (all findings) and prints the top unset candidates.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ENV_NAME = r"([A-Z][A-Z0-9_]{2,})"
# Calls that read one named environment variable, e.g. os.environ.get("X"), get_bool_env_var("X").
ENV_CALL = re.compile(r"(?:\bgetenv|\benviron\.get|\b\w*env\w*_var|\benv_\w+)\(\s*[\"']" + ENV_NAME + r"[\"']")
ENV_INDEX = re.compile(r"\benviron\[\s*[\"']" + ENV_NAME + r"[\"']\s*\]")
# Declarative registries, e.g. `SGLANG_X = EnvBool(False)` inside an Envs class.
ENV_DECL = re.compile(r"^[ \t]*" + ENV_NAME + r"[ \t]*(?::[ \t]*\w+)?[ \t]*=[ \t]*Env\w*\((.*?)\)[ \t]*(?:#.*)?$", re.M)
ARG_DECL = re.compile(r"add_argument\(\s*[\"'](--[a-z0-9][a-z0-9-]*)[\"']")
HELP = re.compile(r"help\s*=\s*[fr]?[\"'](.{0,160})")


def load_recipe(path, env_key, args_key):
    """Collect every `env_key` mapping and `args_key` mapping/list anywhere in the recipe."""
    text = Path(path).read_text()
    try:
        doc = json.loads(text)
    except ValueError:
        try:
            import yaml
        except ImportError:
            sys.exit(f"discover: {path} is not JSON and PyYAML is not installed")
        doc = yaml.safe_load(text)
    env, args = {}, {}

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == env_key and isinstance(v, dict):
                    env.update({str(a): str(b) for a, b in v.items()})
                elif k == args_key and isinstance(v, dict):
                    args.update({"--" + str(a).lstrip("-"): str(b) for a, b in v.items()})
                elif k == args_key and isinstance(v, list):
                    for i, a in enumerate(v):
                        if isinstance(a, str) and a.startswith("--"):
                            nxt = v[i + 1] if i + 1 < len(v) else ""
                            args[a] = "" if str(nxt).startswith("--") else str(nxt)
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(doc)
    return env, args


def scan(sources, suffixes, exclude):
    envs, flags = {}, {}
    for root in sources:
        root = Path(root)
        files = [root] if root.is_file() else sorted(
            p for p in root.rglob("*")
            if p.suffix in suffixes and not exclude.intersection(p.relative_to(root).parts[:-1]))
        for path in files:
            try:
                text = path.read_text(errors="replace")
            except OSError:
                continue
            where = lambda m: f"{path}:{text.count(chr(10), 0, m.start()) + 1}"
            for rx, kind in ((ENV_DECL, "defined"), (ENV_CALL, "read"), (ENV_INDEX, "read")):
                for m in rx.finditer(text):
                    e = envs.setdefault(m.group(1), {"defined": [], "read": [], "default": None})
                    e[kind].append(where(m))
                    if kind == "defined" and e["default"] is None:
                        e["default"] = m.group(2).strip()
            for m in ARG_DECL.finditer(text):
                h = HELP.search(text, m.end(), m.end() + 600)
                f = flags.setdefault(m.group(1), {"defined": [], "help": ""})
                f["defined"].append(where(m))
                f["help"] = f["help"] or (" ".join(h.group(1).split()) if h else "")
    return envs, flags


def parse_help(path, flags):
    """Add the options of a saved `<server> --help` (argparse layout) to `flags`."""
    name, text = None, []
    for line in Path(path).read_text(errors="replace").splitlines() + ["  --"]:
        m = re.match(r"^\s{1,8}(--[a-z0-9][a-z0-9-]*)", line)
        if m or line.strip() == "--":
            if name:
                f = flags.setdefault(name, {"defined": [], "help": ""})
                f["defined"].append(f"{path} (--help)")
                f["help"] = f["help"] or " ".join(" ".join(text).split())[:200]
            name, text = (m.group(1), [line[m.end():]]) if m else (None, [])
        elif name:
            text.append(line)


def score(name, sites, hints):
    text = (name + " " + " ".join(sites)).lower()
    return sorted({h for h in hints if h.lower() in text})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", action="append", required=True, help="installed source root or file (repeatable)")
    ap.add_argument("--recipe", help="effective recipe (JSON or YAML) holding env/args mappings")
    ap.add_argument("--help-text", action="append", default=[],
                    help="saved `<server> --help` output from the serving image (repeatable); "
                         "authoritative where options are generated rather than declared")
    ap.add_argument("--env-key", default="env", help="recipe key of environment mappings")
    ap.add_argument("--args-key", default="args", help="recipe key of launch-argument mappings or lists")
    ap.add_argument("--hint", action="append", default=[], help="model/backend/operator keyword to rank by (repeatable)")
    ap.add_argument("--suffix", action="append", default=None, help="file suffixes to scan (default .py)")
    ap.add_argument("--exclude-dir", action="append", default=None,
                    help="directory names to skip below a source root (default test, tests)")
    ap.add_argument("--top", type=int, default=30, help="unset candidates to print")
    ap.add_argument("-o", "--out", required=True, help="output directory")
    a = ap.parse_args(argv)

    env_set, args_set = load_recipe(a.recipe, a.env_key, a.args_key) if a.recipe else ({}, {})
    envs, flags = scan(a.source, set(a.suffix or [".py"]), set(a.exclude_dir or ["test", "tests"]))
    for path in a.help_text:
        parse_help(path, flags)
    rows = []
    for name, e in envs.items():
        rows.append({"kind": "env", "name": name, "recipe_value": env_set.get(name),
                     "default": e["default"], "defined": e["defined"], "read": e["read"],
                     "hints": score(name, e["defined"] + e["read"], a.hint)})
    for flag, f in flags.items():
        rows.append({"kind": "arg", "name": flag, "recipe_value": args_set.get(flag),
                     "help": f["help"], "defined": f["defined"], "hints": score(flag + " " + f["help"], f["defined"], a.hint)})
    rows.sort(key=lambda r: (r["recipe_value"] is not None, -len(r["hints"]), r["kind"], r["name"]))
    unread = sorted(set(env_set) - set(envs))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"sources": a.source, "recipe": a.recipe, "hints": a.hint, "candidates": rows,
           "recipe_env_not_found_in_sources": unread,
           "counts": {"env": len(envs), "arg": len(flags),
                      "unset": sum(r["recipe_value"] is None for r in rows)}}
    (out / "candidates.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{len(envs)} env switches, {len(flags)} launch options; {doc['counts']['unset']} unset in the recipe")
    for r in [r for r in rows if r["recipe_value"] is None][:a.top]:
        print(f"  {r['kind']:3} {r['name']:48} hints={','.join(r['hints']) or '-':20} {(r['defined'] or r['read'])[0]}")
    if unread:
        print("recipe env not read by the scanned sources:", ", ".join(unread))
    return 0


if __name__ == "__main__":
    sys.exit(main())
