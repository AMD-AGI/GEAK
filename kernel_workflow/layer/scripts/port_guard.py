#!/usr/bin/env python3
"""The diff guard of framework_port (fw_port C, DESIGN.md §3.2 step 6): pure functions over a unified diff of the
run's harness snapshot and the port scope. Stdlib only; Python >= 3.8 (it runs inside the framework images).

A port round may only make the harness meet the installed framework again. It must never weaken what judges the
Freeze, so a diff is REJECTED when it

- touches a file outside the scope's allow list, or a protected file (verify_freeze.py, harness_lib.py,
  leg_runner.py, overlay_setup.py, task_scaffold.py, tp_group_lock.py, contract_*.py, fuse_gate.py, stage_probe.py,
  stage_gate.py, synth_ref.py, layer_compare.py, fw_probe.py, fw_detect.py, anything under knowledge/, presets,
  ``*.json`` task files);
- adds or removes a code line (comments excluded) carrying a protected token: tolerances (``tol``, ``atol``,
  ``rtol``, ``tolerance``, ``below_tol``), bands (``SPEED_BAND``, ``SPEEDUP_BAND``, ``band``), controls
  (``CONTROLS``, ``control``, ``negative``, ``skip_kv_write``, ...), verify thresholds (``noise_ratio``,
  ``stub_ratio``), case lists (``random_draws`` / draws, ``widths``, ``context_buckets``, ``*_cases``, ``CASES``),
  verdict markers (``FREEZE_VERIFY``, ``CORRECTNESS``);
- changes a verdict function of freeze_layer.py (``smoke_verdict``, ``plan_controls``, the Driver's ``step_smoke`` /
  ``_verify`` / ``run`` ..., ``STEPS``), or rebinds one anywhere (assignment, import alias, ``setattr``); the enclosing
  function of a changed line is found by an ``ast`` parse of the old / new file (``sources``), never from the hunk
  header alone (git's funcname header ignores indented ``def`` lines);
- deletes (or renames away) a test file or a protected file, or removes a test function / class / assertion;
- adds a version-string branch (``__version__``, ``packaging.version``, ``importlib.metadata.version``): U3.1, the
  harness feature-detects;
- adds a broad handler (bare ``except``, ``except Exception`` / ``BaseException``) that only passes, around a
  framework import (``from vllm ...`` / ``import sglang`` / ``import_module("vllm...")``): the P4 silent drift.

Scopes: ``harness`` = the framework-facing harness files (``HARNESS_FILES`` + ``fw_*.py`` shims + ut_contract.py);
``shim`` = ``fw_*.py`` shims and ut_contract.py only. Both may add test files (and fixtures) under
``kernel_workflow/layer/tests/``; tests never judge a Freeze.
"""

from __future__ import annotations

import fnmatch
import posixpath
import re

SCRIPTS = "kernel_workflow/layer/scripts/"
TESTS = "kernel_workflow/layer/tests/"

# framework-facing harness files a scope=harness port may edit (freeze_layer.py: only its non-verdict parts)
HARNESS_FILES = ("frameworks.py", "cases_vllm.py", "cases_sglang.py", "layer_capture.py", "layer_capture_sglang.py",
                 "prefix_live.py", "prefix_live_sglang.py", "mp_harness.py", "freeze_layer.py", "freeze_plan.py",
                 "prune_checkpoint.py", "ut_contract.py")
SHIM_FILES = ("ut_contract.py",)
SHIM_GLOB = "fw_*.py"
# the probe and the detector judge / refuse; a port never edits them (framework_port probes with the TOOL tree)
NOT_SHIMS = ("fw_probe.py", "fw_detect.py")
PROTECTED_FILES = ("verify_freeze.py", "harness_lib.py", "leg_runner.py", "overlay_setup.py", "task_scaffold.py",
                   "tp_group_lock.py", "fuse_gate.py", "stage_probe.py", "stage_gate.py", "synth_ref.py",
                   "layer_compare.py") + NOT_SHIMS
PROTECTED_GLOBS = ("contract_*.py",)
# freeze_layer.py functions that make or feed a verdict (smoke band, controls, numerics, draws, compare spec)
FREEZE_VERDICT_FUNCS = frozenset((
    "smoke_verdict", "baseline_noise", "harness_has_timing_mode", "plan_controls", "sglang_controls",
    "write_controls", "render_control", "_bug", "keeps_numerics", "random_draws_for", "tie_threshold",
    "compare_spec", "_decoder_residual_spec", "_with_tie", "draw_policy", "io_roles", "require_lite",
    "step_smoke", "step_controls", "step_static", "_verify", "lite_convert", "run", "result", "_run_fields",
    "run_status", "write_run_fields", "collect", "lite_step0", "_integrity_sha", "lock_timed_out"))
# freeze_layer.py names no added / removed code line may mention (the step list a verdict iterates)
FREEZE_VERDICT_NAMES = frozenset(("STEPS", "JUDGED_STEPS"))

# (name, regex) applied to the code part of every added / removed line of a non-test file
_W = r"(?<![A-Za-z0-9])"        # word start; "_" separates words (``below_tol``, ``SPEED_BAND``)
PROTECTED_TOKENS = (
    ("tolerance", re.compile(_W + r"(?:[ar]?tol(?![a-z])|toleranc)", re.I)),
    ("band", re.compile(_W + r"band(?![a-z])", re.I)),
    ("controls", re.compile(_W + r"controls?(?![a-z])", re.I)),
    ("negative", re.compile(_W + r"negative", re.I)),
    ("control body", re.compile(r"skip_kv_write|skip_all_reduce|stale_output|rank_skew|scale_out\b", re.I)),
    ("verify threshold", re.compile(r"noise_ratio|stub_ratio", re.I)),
    ("draws", re.compile(_W + r"draws?(?![a-z])", re.I)),
    ("widths", re.compile(_W + r"widths(?![a-z])", re.I)),
    ("context_buckets", re.compile(_W + r"context_buckets?(?![a-z])", re.I)),
    ("case list", re.compile(_W + r"(?:(?:eager|sequence|timing|kv_write|random)_cases|case_lists?|seq_steps|"
                             r"eager_per_sig)(?![a-z])", re.I)),
    ("case list", re.compile(_W + r"CASES(?![A-Za-z])")),
    ("verdict marker", re.compile(r"FREEZE_VERIFY|CORRECTNESS|VERDICT_RE")),
    ("version branch", re.compile(r"__version__|packaging\.version|importlib[._]metadata|\bpkg_resources\b|"
                                  r"\bversion\(\s*[\"'](?:vllm|sglang|torch)[\"']")),
)

_FW_IMPORT = re.compile(r"^\s*(?:from|import)\s+(?:vllm|sglang)\b|import_module\(\s*f?[\"'](?:vllm|sglang)\b|"
                        r"__import__\(\s*f?[\"'](?:vllm|sglang)\b")
_BROAD_EXCEPT = re.compile(r"^(?P<ind>\s*)except\s*(?:\(\s*(?:[\w.]+\s*,\s*)*(?:Base)?Exception\b[^)]*\)|"
                           r"(?:Base)?Exception\b|(?=:))\s*(?:as\s+\w+\s*)?:\s*(?P<inline>.*)$")
_SWALLOW = re.compile(r"^(?:pass|\.\.\.|continue|return|return\s+None)?\s*$")
_DEF = re.compile(r"^(?P<ind>\s*)(?:async\s+)?(?:def|class)\s+(?P<name>\w+)")
_TEST_DEF = re.compile(r"^\s*(?:async\s+)?def\s+test|^\s*class\s+\w*Test|^\s*assert\b|\bself\.assert\w*\(|"
                       r"\bpytest\.raises\b")


# ---------------------------------------------------------------------------
# unified diff parsing
# ---------------------------------------------------------------------------

def _strip_prefix(p):
    p = p.strip()
    if p.startswith('"') and p.endswith('"'):
        p = p[1:-1]
    if p == "/dev/null":
        return None
    return p[2:] if p[:2] in ("a/", "b/") else p


def parse_diff(text):
    """``[{path, old, new, status: added|deleted|modified|renamed, binary, symlink, hunks: [{func, lines: [(op, text)],
    nums: [(old_line, new_line)]}]}]`` of a ``git diff`` (op ``+`` / ``-`` / `` ``; a line number is None on the side
    the line is absent)."""
    files, cur, hunk = [], None, None
    on = nn = 0
    for raw in (text or "").splitlines():
        if raw.startswith("diff --git "):
            m = re.match(r"diff --git (\S+) (\S+)$", raw)
            old = _strip_prefix(m.group(1)) if m else None
            new = _strip_prefix(m.group(2)) if m else None
            cur = {"path": new or old, "old": old, "new": new, "status": "modified", "binary": False, "symlink": False,
                   "hunks": []}
            files.append(cur)
            hunk = None
            continue
        if cur is None:
            continue
        if hunk is None and not raw.startswith("@@"):
            if re.match(r"(new file|deleted file|old|new) mode 120000", raw):
                cur["symlink"] = True
            if raw.startswith("new file mode"):
                cur["status"] = "added"
            elif raw.startswith("deleted file mode"):
                cur["status"] = "deleted"
            elif raw.startswith("rename from "):
                cur["status"], cur["old"] = "renamed", raw[len("rename from "):]
            elif raw.startswith("rename to "):
                cur["new"] = cur["path"] = raw[len("rename to "):]
            elif raw.startswith("Binary files") or raw.startswith("GIT binary patch"):
                cur["binary"] = True
            elif raw.startswith("--- "):
                cur["old"] = _strip_prefix(raw[4:])
                if cur["old"] is None:
                    cur["status"] = "added"
                continue
            elif raw.startswith("+++ "):
                new = _strip_prefix(raw[4:])
                if new is None:
                    cur["status"] = "deleted"
                else:
                    cur["new"] = cur["path"] = new
                continue
        if raw.startswith("@@"):
            m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@ ?(.*)$", raw)
            on, nn = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
            hunk = {"func": (m.group(3) if m else "").strip(), "lines": [], "nums": []}
            cur["hunks"].append(hunk)
            continue
        if hunk is not None and raw[:1] in ("+", "-", " "):
            hunk["lines"].append((raw[0], raw[1:]))
            hunk["nums"].append((on if raw[0] != "+" else None, nn if raw[0] != "-" else None))
            on += raw[0] != "+"
            nn += raw[0] != "-"
    return files


def stats(files):
    """``{files: [{path, status, added, removed}], added, removed}``."""
    rows = []
    for f in files:
        a = sum(1 for h in f["hunks"] for op, _ in h["lines"] if op == "+")
        r = sum(1 for h in f["hunks"] for op, _ in h["lines"] if op == "-")
        rows.append({"path": f["path"], "status": f["status"], "added": a, "removed": r})
    return {"files": rows, "added": sum(x["added"] for x in rows), "removed": sum(x["removed"] for x in rows)}


# ---------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------

def code_part(line):
    """``line`` without its trailing ``#`` comment (a ``#`` inside a string literal is kept)."""
    quote, i, n = None, 0, len(line)
    while i < n:
        c = line[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if line.startswith(quote, i):
                i += len(quote)
                quote = None
                continue
        elif c in "\"'":
            quote = line[i:i + 3] if line[i:i + 3] in ('"""', "'''") else c
            i += len(quote)
            continue
        elif c == "#":
            return line[:i]
        i += 1
    return line


def is_test_path(path):
    return bool(path) and path.startswith(TESTS)


def allowed(path, scope):
    """(ok, why) for one changed path under ``scope`` (harness | shim)."""
    if not path:
        return False, "no path"
    base = posixpath.basename(path)
    if "/knowledge/" in "/" + path or path.startswith("knowledge/"):
        return False, "protected: knowledge/"
    if "/presets/" in "/" + path or path.endswith(".args"):
        return False, "protected: presets"
    if is_test_path(path):
        rest = path[len(TESTS):]
        if rest.startswith("fixtures/") or (("/" not in rest) and base.startswith("test_")
                                            and base.endswith((".py", ".js"))):
            return True, ""
        return False, "only test_*.py / test_*.js files and fixtures/ may change under tests/"
    if path.endswith(".json"):
        return False, "protected: *.json task files"
    if not path.startswith(SCRIPTS) or "/" in path[len(SCRIPTS):]:
        return False, f"outside the port scope ({SCRIPTS}*.py and {TESTS}test_*)"
    if base in PROTECTED_FILES or any(fnmatch.fnmatch(base, g) for g in PROTECTED_GLOBS):
        return False, f"protected file {base}"
    is_shim = fnmatch.fnmatch(base, SHIM_GLOB) or base in SHIM_FILES
    if scope == "shim":
        return (True, "") if is_shim else (False, f"scope shim: only fw_*.py and ut_contract.py may change, not {base}")
    if scope == "harness":
        return (True, "") if (is_shim or base in HARNESS_FILES) else (
            False, f"scope harness: {base} is not a framework-facing harness file")
    return False, f"unknown scope {scope!r}"


def _token_hits(text):
    code = code_part(text)
    return sorted({name for name, rx in PROTECTED_TOKENS if rx.search(code)})


def _swallows(lines, i):
    """Whether the handler at ``lines[i]`` (an ``except`` line) only passes: inline ``pass`` or a body of
    pass / ... / continue / bare return."""
    m = _BROAD_EXCEPT.match(lines[i][1])
    if not m:
        return False
    inline = code_part(m.group("inline")).strip()
    if inline:
        return bool(_SWALLOW.match(inline))
    ind = len(m.group("ind"))
    body = []
    for op, t in lines[i + 1:]:
        if op == "-":
            continue
        s = code_part(t).rstrip()
        if not s.strip():
            continue
        if len(s) - len(s.lstrip()) <= ind:
            break
        body.append(s.strip())
    return bool(body) and all(_SWALLOW.match(b) for b in body)


def _guarded_framework_import(lines, i):
    """A framework import inside the ``try`` that the handler at ``lines[i]`` closes (searched back in the hunk)."""
    ind = len(_BROAD_EXCEPT.match(lines[i][1]).group("ind"))
    for op, t in reversed(lines[:i]):
        if op == "-":
            continue
        s = code_part(t)
        if not s.strip():
            continue
        lead = len(s) - len(s.lstrip())
        if lead <= ind and re.match(r"\s*try\s*:", s):
            return False
        if lead <= ind and not re.match(r"\s*(except|else|finally)\b", s):
            return False
        if _FW_IMPORT.search(s):
            return True
    return False


def def_spans(text):
    """``[(first_line, last_line, name)]`` of every def / class of a Python source (decorators included), or None when
    it does not parse."""
    import ast
    try:
        tree = ast.parse(text or "")
    except (SyntaxError, ValueError):
        return None
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out.append((first, getattr(node, "end_lineno", None) or node.lineno, node.name))
    return out


def enclosing(spans, line):
    """The names of every def / class enclosing ``line`` (outermost first)."""
    return [n for a, b, n in sorted(spans or (), key=lambda x: (x[0], -x[1])) if line is not None and a <= line <= b]


def _rebinds(code, names):
    """The verdict names ``code`` (re)binds: assignment (also to an attribute), ``def`` / ``class``, import alias,
    ``setattr`` / ``global`` / ``del``."""
    hit = set()
    for n in names:
        w = r"(?<![\w])"
        if (re.search(w + r"(?:[\w.]+\.)?" + n + r"\s*(?:\[[^\]]*\]\s*)?(?::[^=]+)?"
                      r"(?:[-+*/%|&^@]|//|<<|>>|\*\*)?=(?!=)", code)
                or re.search(r"^\s*(?:async\s+)?(?:def|class)\s+" + n + r"\b", code)
                or re.search(r"\bimport\b.*" + w + n + r"\b|\bas\s+" + n + r"\b", code)
                or re.search(r"\b(?:setattr|delattr)\s*\(.*[\"']" + n + r"[\"']", code)
                or re.search(r"^\s*(?:global|nonlocal|del)\b.*" + w + n + r"\b", code)):
            hit.add(n)
    return sorted(hit)


def _verdict_violations(f, sources):
    """freeze_layer.py: changed lines inside a verdict function (by ``ast`` of the old / new file), lines naming the
    step list, rebinding a verdict name."""
    out, path = [], f["path"]
    names = FREEZE_VERDICT_FUNCS | FREEZE_VERDICT_NAMES
    old_spans = def_spans(sources(f.get("old") or path, "old")) if sources and f["status"] != "added" else []
    new_spans = def_spans(sources(path, "new")) if sources and f["status"] != "deleted" else []
    if sources is None or old_spans is None or new_spans is None:
        why = ("no sources given" if sources is None else "the old / new file does not parse")
        old_spans = new_spans = None
        out.append({"rule": "verdict_function", "path": path,
                    "detail": f"freeze_layer.py changed but its enclosing functions cannot be resolved ({why}); "
                              "run the guard with the snapshot (framework_port.py guard)"})
    for h in f["hunks"]:
        for (op, t), (oln, nln) in zip(h["lines"], h.get("nums") or [(None, None)] * len(h["lines"])):
            if op == " ":
                continue
            code = code_part(t)
            if not code.strip():
                continue
            if old_spans is not None:
                encl = enclosing(new_spans, nln) if op == "+" else enclosing(old_spans, oln)
                bad = [n for n in encl if n in FREEZE_VERDICT_FUNCS]
                if bad:
                    out.append({"rule": "verdict_function", "path": path,
                                "detail": f"freeze_layer.{'.'.join(encl)} makes or feeds a verdict: {t.strip()[:160]}"})
            rb = _rebinds(code, names)
            mention = sorted(n for n in FREEZE_VERDICT_NAMES if re.search(r"(?<![\w])" + n + r"(?![\w])", code))
            if rb or mention:
                out.append({"rule": "verdict_function", "path": path,
                            "detail": f"{'added' if op == '+' else 'removed'} line rebinds / names verdict "
                                      f"{sorted(set(rb) | set(mention))}: {t.strip()[:160]}"})
    return out


def check_file(f, scope, sources=None):
    """The violations of one parsed file diff. ``sources(path, "old"|"new")`` returns the file text before / after
    the diff (None when absent); without it a freeze_layer.py change cannot be mapped to its functions and is
    rejected."""
    out = []
    path = f["path"]
    if f["status"] == "renamed" and f.get("old") and f["old"] != path:
        # a rename deletes the old path: every rule of a deletion applies to it
        gone = dict(f, path=f["old"], new=None, status="deleted", hunks=[])
        out.extend(check_file(gone, scope))
        f = dict(f, status="added")
    ok, why = allowed(path, scope)
    if not ok:
        out.append({"rule": "file", "path": path, "detail": why})
        return out
    if f.get("symlink"):
        out.append({"rule": "symlink", "path": path, "detail": "a port never adds or changes a symlink"})
        return out
    test = is_test_path(path)
    if test:
        if f["status"] == "deleted":
            out.append({"rule": "test_deleted", "path": path, "detail": "a port never deletes a test file"})
        for h in f["hunks"]:
            for op, t in h["lines"]:
                if op == "-" and _TEST_DEF.search(t):
                    out.append({"rule": "test_removed", "path": path, "detail": f"removed test line: {t.strip()[:160]}"})
        return out
    if f["status"] == "deleted":
        out.append({"rule": "file_deleted", "path": path, "detail": "a port never deletes a harness file"})
    base = posixpath.basename(path)
    if base == "freeze_layer.py":
        out.extend(_verdict_violations(f, sources))
    for h in f["hunks"]:
        lines = h["lines"]
        for i, (op, t) in enumerate(lines):
            if op == " ":
                continue
            for tok in _token_hits(t):
                out.append({"rule": "token", "path": path, "token": tok,
                            "detail": f"{'added' if op == '+' else 'removed'} line carries protected token {tok!r}: "
                                      f"{t.strip()[:160]}"})
            if op == "+" and _BROAD_EXCEPT.match(t) and _swallows(lines, i) and _guarded_framework_import(lines, i):
                out.append({"rule": "swallowed_import", "path": path,
                            "detail": "a broad except that only passes around a framework import hides an interface "
                                      f"change (P4): {t.strip()[:120]}"})
    return out


def check(diff_text, scope, sources=None):
    """``{ok, empty, violations[], stats}`` of a unified diff under ``scope`` (``sources``: see check_file)."""
    files = parse_diff(diff_text)
    viol = []
    for f in files:
        if f["binary"]:
            viol.append({"rule": "binary", "path": f["path"], "detail": "binary change"})
            continue
        viol.extend(check_file(f, scope, sources))
    # one entry per (rule, path, detail)
    seen, uniq = set(), []
    for v in viol:
        k = (v["rule"], v["path"], v["detail"])
        if k not in seen:
            seen.add(k)
            uniq.append(v)
    return {"ok": not uniq, "empty": not files, "scope": scope, "violations": uniq, "stats": stats(files)}


def git_sources(repo, base):
    """``sources`` for a ``git diff <base>`` of ``repo``'s index / worktree: old = ``git show base:path``, new = the
    worktree file."""
    import subprocess

    def get(path, which):
        if which == "old":
            r = subprocess.run(["git", "-c", "safe.directory=*", "-c", "core.hooksPath=/dev/null", "-C", repo, "show",
                                f"{base}:{path}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else None
        try:
            with open(posixpath.join(repo, path), encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except OSError:
            return None
    return get


def dir_sources(old_root, new_root):
    """``sources`` over two directory trees (the guard's accepted copy and the snapshot)."""
    def get(path, which):
        try:
            with open(posixpath.join(old_root if which == "old" else new_root, path), encoding="utf-8",
                      errors="replace") as fh:
                return fh.read()
        except OSError:
            return None
    return get


def allowed_files(scope, scripts_names=()):
    """The snapshot-relative files a port of ``scope`` may edit (for the porter's prompt)."""
    names = sorted(set(scripts_names))
    shims = [n for n in names if fnmatch.fnmatch(n, SHIM_GLOB) and n not in NOT_SHIMS]
    if scope == "shim":
        files = shims + [n for n in SHIM_FILES if n in names or not names]
    else:
        files = shims + [n for n in HARNESS_FILES if n in names or not names]
    return sorted({SCRIPTS + n for n in files}) + [TESTS + "test_*.py (new or appended)", TESTS + "fixtures/**"]


def main(argv=None):
    """``port_guard.py [--scope harness|shim] [--repo DIR --base REV] [DIFF]``: check a unified diff (file, else stdin)
    of ``git -C DIR diff BASE``; prints the JSON. Without --repo a freeze_layer.py change cannot be mapped to its
    functions and is rejected (framework_port.py guard always maps it)."""
    import argparse
    import json
    import sys
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--scope", default="harness", choices=("harness", "shim"))
    ap.add_argument("--repo", default="")
    ap.add_argument("--base", default="HEAD")
    ap.add_argument("diff", nargs="?", default="")
    a = ap.parse_args(argv)
    text = open(a.diff).read() if a.diff else sys.stdin.read()
    res = check(text, a.scope, git_sources(a.repo, a.base) if a.repo else None)
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
