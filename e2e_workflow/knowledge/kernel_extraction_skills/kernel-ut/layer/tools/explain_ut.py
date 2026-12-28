#!/usr/bin/env python3
"""``mkut.py explain --task T`` (UNPINNED method tool; moved verbatim from the pinned mkut.py, MKSLIM-J5): prints the
task's verdict/ut.json problems, what changed since the lock and the next step. Read only, decides nothing (the
verdict is verdict/ut.json, written by ``mkut.py verify ut``). ``mkut.py explain`` dispatches here (same arguments).
"""
import os
import sys

sys.dont_write_bytecode = True
LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")
sys.path.insert(0, JUDGE)
import cold_verify as CV  # noqa: E402


def _json(p, d=None):
    return CV._json(p, d)


def explain(task):
    v = _json(os.path.join(task, "verdict", "ut.json"))
    inp = _json(os.path.join(task, "verdict", "ut.inputs.json"))
    print(f"locked: {bool(inp)}  verdict: {'none' if not v else ('PASS' if v.get('ok') else 'FAIL')}")
    for p in (v or {}).get("problems") or []:
        print(f"  [{p.get('gate')}] {p.get('text')}" if isinstance(p, dict) else f"  {p}")
    if inp:
        files, dirs = CV.locked_set(task)
        ch = [r for r in set(inp["files"]) | set(files) if inp["files"].get(r) != files.get(r)]
        ch += [r for r in set(inp["dirs"]) | set(dirs) if inp["dirs"].get(r) != dirs.get(r)]
        cand = [r for r in ch if r == "kernel_src" or r.startswith("kernel_src/")]
        print(f"changed since lock: {sorted(set(ch) - set(cand)) or 'none'}; candidate area (kernel_src): {cand or 'none'}")
    nxt = ("Module B may start" if v and v.get("ok") else "fix the method, rm -r verdict && chmod -R u+w the task, "
           "re-run, re-lock" if v else "lock ut, then verify ut" if not inp else "verify ut")
    print(f"next: {nxt}")
    return 0


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="mkut.py explain")
    ap.add_argument("--task", required=True)
    a = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    return explain(os.path.abspath(a.task))


if __name__ == "__main__":
    sys.exit(main(sys.argv[2:] if sys.argv[1:2] == ["explain"] else sys.argv[1:]))
