#!/usr/bin/env python3
"""Render the AITER source walkthroughs (`knowledge/operator/*/backend/*_aiter.md`) from a pinned AITER checkout.

`aiter_scope.yaml` (next to this script) is the input: for every page, its title, a short human intro, and the AITER
files, config directories, code-object directories and tests it covers. The page body (entry points, docstring
summary, what changed upstream) is extracted from the checkout at the pinned commit, so a refresh is:

    git -C /path/to/aiter fetch && git -C /path/to/aiter checkout <new-commit>
    python3 tools/agent/aiter_pages.py --aiter /path/to/aiter --refresh   # move scope to HEAD: renames, removals,
                                                                          # new sibling files (review the diff)
    python3 tools/agent/aiter_pages.py --aiter /path/to/aiter             # rewrite the pages
    python3 tools/agent/aiter_pages.py --aiter /path/to/aiter --check     # exit 1 if a page is stale

The checkout needs `aiter/`, `csrc/`, `op_tests/` at HEAD (a sparse, blob-less clone is enough); `hsa/` is read
from git trees only. Pages whose scope entry has `manual: true` are hand-written and only have their pins checked.
"""
import argparse
import ast
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCOPE = Path(__file__).with_name("aiter_scope.yaml")
REPO = "https://github.com/ROCm/aiter"
MAX_SYMBOLS = 8
MAX_CHANGES = 12
SOURCE_EXT = (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".s")
# Commit tags worth an agent's attention, in priority order; untagged subjects rank after them.
TAG_RANK = ["perf", "kernel", "bugfix", "feature", "flydsl", "asm", "hip", "ck", "opus", "triton/gluon", "config",
            "tuning", "tune", "moe", "mla"]
NOISE = re.compile(r"\[(ci|test|doc|docs|build)\]|^revert|^merge|^ci[:(]|^test[:(]|^docs?[:(]", re.I)
OTHER_GPU = re.compile(r"gfx1[0-9]{3}|rdna|mi308|gfx90a", re.I)


def git(aiter, *args):
    return subprocess.run(["git", "-C", str(aiter), *args], check=True, capture_output=True, text=True).stdout


def blob(aiter, commit, path):
    return f"{REPO}/blob/{commit}/{path}"


def tree(aiter, commit, path):
    return f"{REPO}/tree/{commit}/{path}"


# ---------------------------------------------------------------- extraction from source

def first_sentence(text, limit=220):
    text = " ".join((text or "").split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


def py_facts(src):
    try:
        mod = ast.parse(src)
    except SyntaxError:
        return [], ""
    names, doc = [], ast.get_docstring(mod) or ""
    for node in mod.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("__"):
            names.append(node.name)
            if not doc and not node.name.startswith("_"):
                doc = ast.get_docstring(node) or ""
    # public names first: they are the entry points; private ones are kernels/helpers
    names.sort(key=lambda n: n.startswith("_"))
    return names, doc


CPP_KERNEL = re.compile(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?(?:static\s+)?void\s+(\w+)")
CPP_FUNC = re.compile(r"^(?:template\s*<[^>]*>\s*)?(?:static\s+|inline\s+|__host__\s+|__device__\s+)*"
                      r"[\w:<>,]+[\s*&]+(\w+)\s*\([^;]*$", re.M)
CPP_SKIP = {"if", "for", "while", "switch", "return", "sizeof", "defined", "static_assert", "main"}


def cpp_facts(src):
    names = list(dict.fromkeys(CPP_KERNEL.findall(src)))
    if not names:
        names = [n for n in dict.fromkeys(CPP_FUNC.findall(src)) if n not in CPP_SKIP]
    m = re.search(r"/\*\*?(.*?)\*/", src[:3000], re.S)
    doc = re.sub(r"^\s*\*\s?", "", m.group(1), flags=re.M) if m else ""
    if re.search(r"copyright|license|spdx", doc, re.I):
        doc = ""
    return names, doc


def facts(aiter, path):
    p = Path(aiter) / path
    if not p.is_file():
        return None
    src = p.read_text(errors="replace")
    return py_facts(src) if path.endswith(".py") else cpp_facts(src)


# ---------------------------------------------------------------- upstream history

def renames_and_removals(aiter, old, new):
    moved, removed, added = {}, set(), []
    for line in git(aiter, "diff", "--name-status", "--find-renames=60%", old, new).splitlines():
        parts = line.split("\t")
        if parts[0].startswith("R"):
            moved[parts[1]] = parts[2]
        elif parts[0] == "D":
            removed.add(parts[1])
        elif parts[0] == "A":
            added.append(parts[1])
    return moved, removed, added


def changes(aiter, old, new, paths):
    """Upstream commits between the two pins that touch `paths`, most relevant first."""
    if not paths:
        return []
    out = git(aiter, "log", "--no-merges", "--format=%cs\t%s", f"{old}..{new}", "--", *paths)
    rows = []
    for line in out.splitlines():
        date, subj = line.split("\t", 1)
        if NOISE.search(subj):
            continue
        tags = [t.lower() for t in re.findall(r"\[([^\]]+)\]", subj)]
        rank = min([TAG_RANK.index(t) for t in tags if t in TAG_RANK] or [len(TAG_RANK)])
        if OTHER_GPU.search(subj) and "gfx950" not in subj and "gfx942" not in subj:
            rank += len(TAG_RANK)  # other-GPU-only work sinks below MI300/MI355 work
        rows.append((rank, date, subj))
    rows.sort(key=lambda r: (r[0], r[1]), reverse=False)
    picked = sorted(rows[:MAX_CHANGES], key=lambda r: r[1], reverse=True)
    return [(d, s) for _, d, s in picked], len(rows)


def link_pr(subj):
    return re.sub(r"\(#(\d+)\)", lambda m: f"([#{m.group(1)}]({REPO}/pull/{m.group(1)}))", subj)


# ---------------------------------------------------------------- refresh (move the scope to a new pin)

def tokens(path):
    stem = Path(path).stem.lower()
    return {t for t in re.split(r"[_\-.]+", stem) if len(t) > 2 and not t.isdigit()} - GENERIC


# Name tokens too common to tie a new file to a page on their own.
GENERIC = {"kernel", "kernels", "test", "tests", "bench", "utils", "util", "common", "impl", "init", "fwd", "ops",
           "flydsl", "triton", "gluon", "opus", "hip", "asm", "gfx950", "gfx942", "decode", "prefill", "fused",
           "fp8", "fp4", "mxfp4", "mxfp8", "bf16", "fp16", "a8w8", "a16w16", "a4w4", "gemm", "attention", "attn",
           "moe", "multigpu", "triton_test", "interface", "api", "config", "configs", "split", "splitk", "quant",
           "base", "helpers", "helper", "core", "types", "nvfp4", "v2", "v3", "new"}


def refresh(scope, aiter, new):
    old = scope["commit"]
    moved, removed, added = renames_and_removals(aiter, old, new)
    added_src = [a for a in added if a.endswith(SOURCE_EXT) and not re.search(r"/tests?/|op_tests/", a)]
    added_tests = [a for a in added if a.startswith("op_tests/") and a.endswith(".py")]
    report = []
    for page in scope["pages"]:
        if page.get("manual"):
            continue
        log = {"moved": [], "removed": [], "added": []}
        for key in ("files", "tests"):
            kept = []
            for f in page.get(key, []):
                if f in moved:
                    kept.append(moved[f])
                    log["moved"].append(f"{f} -> {moved[f]}")
                elif f in removed:
                    log["removed"].append(f)
                else:
                    kept.append(f)
            page[key] = kept
        # A new file joins a page when it lands in a directory the page already covers and shares a name token
        # with a file the page lists from that directory. Everything else is reported, not guessed.
        by_dir = defaultdict(set)
        for f in page["files"]:
            by_dir[str(Path(f).parent)] |= tokens(f)
        for a in added_src:
            toks = by_dir.get(str(Path(a).parent))
            if toks and len(tokens(a) & toks) >= 2 and not OTHER_GPU.search(a) and a not in page["files"]:
                page["files"].append(a)
                log["added"].append(a)
        new_names = {Path(f).stem.lower() for f in log["added"]}
        for a in added_tests:
            # a new test joins only when it is named after a file the page lists
            stem = Path(a).stem.lower().removeprefix("test_").removeprefix("bench_").removeprefix("test_flydsl_")
            listed = {Path(f).stem.lower() for f in page["files"]} | new_names
            if stem in listed and not OTHER_GPU.search(a) and a not in page.get("tests", []):
                page.setdefault("tests", []).append(a)
                log["added"].append(a)
        page["previous_commit"] = old
        page["files_moved"] = log["moved"]
        page["files_removed"] = log["removed"]
        if any(log.values()):
            report.append((page["path"], log))
    scope["previous_commit"] = old
    scope["previous_date"] = git(aiter, "log", "-1", "--format=%cs", old).strip()
    scope["commit"] = new
    scope["date"] = git(aiter, "log", "-1", "--format=%cs", new).strip()
    covered = {f for p in scope["pages"] for f in p.get("files", [])}
    orphans = [a for a in added_src if a not in covered and re.search(r"gfx950|gfx942|/ops/|csrc/kernels", a)
               and not OTHER_GPU.search(a)]
    return report, orphans


# ---------------------------------------------------------------- render

def render(scope, page, aiter):
    c, short = scope["commit"], scope["commit"][:9]
    prev = page.get("previous_commit") or scope.get("previous_commit")
    lines = ["---", f'title: "{page["title"]}"', "kind: implementation_knowledge", f"operator: {page['operator']}",
             f"backend: {page['backend']}", "provider: aiter", f"source_commit: {c}", f"updated: {scope['date']}",
             "evidence: source_reference", "---", "", f"# {page['h1']}", ""]
    if page.get("intro"):
        lines += [page["intro"].strip(), ""]
    lines += [f"Pinned to AITER [`{short}`]({tree(aiter, c, '')}) ({scope['date']}). Entry points and summaries are "
              "extracted from that source; they say what exists, not what dispatch picks on your GPU or what is "
              "fastest. Open the file for parameters and the launch path.", ""]

    files = [f for f in page.get("files", []) if facts(aiter, f) is not None]
    if prev:
        ch, total = changes(aiter, prev, c, files + page.get("code_objects", []))
        moved, removed = page.get("files_moved", []), page.get("files_removed", [])
        if ch or moved or removed:
            lines += [f"## Upstream changes since `{prev[:9]}` ({scope.get('previous_date', '')})", ""]
            if ch:
                more = f" ({total - len(ch)} more in `git log {prev[:9]}..{short}` on these files)" if total > len(ch) else ""
                lines += [f"Most relevant commits touching these files{more}:", ""]
                lines += [f"- {d} — {link_pr(s)}" for d, s in ch]
                lines.append("")
            if moved:
                lines += ["Moved: " + "; ".join(f"`{m.split(' -> ')[0]}` → `{m.split(' -> ')[1]}`" for m in moved), ""]
            if removed:
                lines += ["Removed upstream (no longer listed): " + ", ".join(f"`{r}`" for r in removed), ""]

    if files:
        lines += ["## Files and entry points", ""]
        recent = set(git(aiter, "diff", "--name-only", prev, c, "--", *files).split()) if prev else set()
        existed = set(git(aiter, "ls-tree", "-r", "--name-only", prev, "--", *files).split()) if prev else set(files)
        existed |= {m.split(" -> ")[1] for m in page.get("files_moved", [])}
        for f in files:
            names, doc = facts(aiter, f)
            mark = " · **new**" if f not in existed else (" · *changed*" if f in recent else "")
            head = f"- [`{f}`]({blob(aiter, c, f)}){mark}"
            if doc:
                head += f" — {first_sentence(doc)}"
            lines.append(head)
            if names:
                shown = ", ".join(f"`{n}`" for n in names[:MAX_SYMBOLS])
                extra = f" +{len(names) - MAX_SYMBOLS}" if len(names) > MAX_SYMBOLS else ""
                lines.append(f"  {shown}{extra}")
        lines.append("")

    objs = page.get("code_objects", [])
    if objs:
        lines += ["## Assembly code objects", "",
                  "Shipped binaries; tile and dispatch metadata sit beside them (CSV/JSON). Count = files at the pin.", ""]
        for d in objs:
            n = len(git(aiter, "ls-tree", "-r", "--name-only", c, "--", d).split())
            if n:
                lines.append(f"- [`{d}`]({tree(aiter, c, d)}) — {n} files")
        lines.append("")

    cfgs = [d for d in page.get("configs", []) if git(aiter, "ls-tree", "--name-only", c, "--", d).strip()]
    if cfgs:
        lines += ["## Tuned configs", "",
                  "Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.", ""]
        for d in cfgs:
            n = len(git(aiter, "ls-tree", "-r", "--name-only", c, "--", d).split())
            lines.append(f"- [`{d}`]({tree(aiter, c, d)})" + (f" — {n} files" if n > 1 else ""))
        lines.append("")

    tests = [t for t in page.get("tests", []) if (Path(aiter) / t).is_file()]
    if tests:
        lines += ["## Tests and benchmarks", ""]
        lines += [f"- [`{t}`]({blob(aiter, c, t)})" for t in tests]
        lines.append("")
    if page.get("history"):
        lines += ["## Older notes", "", f"[GEAK implementation notes]({page['history']}) — dated; check their source "
                  "revision before reusing a claim.", ""]
    return "\n".join(lines).rstrip() + "\n"


def check_manual(scope, page, aiter):
    """Hand-written pages: every pinned AITER path must still exist at the scope commit."""
    text = (ROOT / page["path"]).read_text()
    bad = []
    for commit, path in re.findall(rf"{REPO}/(?:blob|tree)/([0-9a-f]{{40}})/([^)#\s]+)", text):
        if commit != scope["commit"]:
            bad.append(f"pinned to {commit[:9]}: {path}")
        elif not git(aiter, "ls-tree", "--name-only", commit, "--", path.rstrip("/")).strip():
            bad.append(f"missing at pin: {path}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aiter", required=True)
    ap.add_argument("--refresh", action="store_true", help="move the scope to the checkout's HEAD first")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    scope = yaml.safe_load(SCOPE.read_text())
    if a.refresh:
        head = git(a.aiter, "rev-parse", "HEAD").strip()
        report, orphans = refresh(scope, a.aiter, head)
        SCOPE.write_text(yaml.safe_dump(scope, sort_keys=False, allow_unicode=True, width=120))
        for path, log in report:
            print(path)
            for k, v in log.items():
                for x in v:
                    print(f"  {k}: {x}")
        print(f"\n{len(orphans)} new upstream source files matched no page (assign them in aiter_scope.yaml):")
        for o in orphans:
            print("  " + o)
        return 0  # review the scope diff, then render
    stale = []
    for page in scope["pages"]:
        target = ROOT / page["path"]
        if page.get("manual"):
            stale += [f"{page['path']}: {b}" for b in check_manual(scope, page, a.aiter)]
            continue
        new = render(scope, page, a.aiter)
        if not target.exists() or target.read_text() != new:
            if a.check:
                stale.append(page["path"])
            else:
                target.write_text(new)
    for s in stale:
        print(("stale: " if a.check else "check: ") + s)
    return 1 if stale and (a.check or any("missing" in s or "pinned" in s for s in stale)) else 0


if __name__ == "__main__":
    sys.exit(main())
