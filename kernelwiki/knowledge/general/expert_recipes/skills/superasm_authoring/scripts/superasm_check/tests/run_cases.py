#!/usr/bin/env python3
"""Regression cases: every minimal superasm reproduction in cases_superasm.py must be reported with its expected
rules, every fixed twin must be clean of them, and the sample corpus (real agent-written kernels) must have no
error or warning.

    python -m superasm_check.tests.run_cases [--filter NAME] [-v]      # committed fixtures, standard library only
    python -m superasm_check.tests.run_cases --rebuild                 # regenerate tests/cases/ from the builders
                                                                       # (needs superasm, Python >= 3.12)
Exit 0 when every case passes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from superasm_check.cli import check_file, load_launch
from superasm_check.tests import cases_superasm as C

HERE = Path(__file__).resolve().parent
CASES_DIR = HERE / "cases"
SAMPLE_DIR = HERE / "sample"


def rebuild() -> int:
    if not C.HAVE_SUPERASM:
        print("--rebuild needs superasm (ROCm Super Assembler, Python >= 3.12)", file=sys.stderr)
        return 2
    CASES_DIR.mkdir(exist_ok=True)
    for name, c in C.CASES.items():
        try:
            text = str(c["builder"](None, name))
        except AssertionError as ex:
            print(f"{name}: superasm asserts ({str(ex)[:80]}); no fixture")
            continue
        (CASES_DIR / f"{name}.s").write_text(text)
        if c["launch"] is not None:
            (CASES_DIR / f"{name}.meta.json").write_text(json.dumps({"launch": c["launch"]}) + "\n")
    print(f"wrote fixtures to {CASES_DIR}")
    return 0


def check_case(name: str, c: dict) -> tuple[bool, list[str], list[dict]]:
    """(ok, reasons, findings) for one case, from its committed fixture."""
    p = CASES_DIR / f"{name}.s"
    if not p.exists():
        if c["superasm_asserts"]:
            return True, ["caught by superasm itself at build time (no .s)"], []
        return False, [f"missing fixture {p.name}"], []
    res = check_file(p, launch=load_launch(None, p))
    got = {(f["rule"], f["severity"]) for f in res["findings"]}
    got_rules = {r for r, _ in got}
    why = []
    for e in c["expect"]:
        rule, _, sev = e.partition(":")
        if (rule, sev or "error") not in got:
            why.append(f"missing {rule}/{sev or 'error'}")
    absent = list(c["absent"])
    if c["fixed_of"]:
        absent += [e.partition(":")[0] for e in C.CASES[c["fixed_of"]]["expect"]]
    why += [f"unexpected {r}" for r in absent if r in got_rules]
    expected = {e.partition(":")[0] for e in c["expect"]}
    others = sorted({f["rule"] for f in res["findings"] if f["severity"] == "error" and f["rule"] not in expected})
    if others:                                     # cases are minimal: any other error is suspicious
        why.append(f"other errors {others}")
    return not why, why, res["findings"]


def sample_files() -> list[Path]:
    return sorted(SAMPLE_DIR.glob("*.s"))


def check_sample(p: Path) -> list[dict]:
    """error/warn findings on a sample-corpus kernel (expected: none)."""
    res = check_file(p, launch=load_launch(None, p))
    return [f for f in res["findings"] if f["severity"] in ("error", "warn")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    if a.rebuild:
        return rebuild()
    fails = n = 0
    for name, c in C.CASES.items():
        if a.filter and a.filter not in name:
            continue
        ok, why, findings = check_case(name, c)
        n += 1
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:28s} expect={list(c['expect'])}" + (f"  <- {'; '.join(why)}" if why else ""))
        if a.v or not ok:
            for f in findings:
                if f["severity"] != "info" or a.v:
                    print(f"        {f['severity']:5s} {f['rule']:22s} line {f['line']}: {f['message'][:140]}")
    print(f"\n{n - fails}/{n} regression cases pass")
    sfails = 0
    for p in sample_files():
        bad = check_sample(p)
        sfails += bool(bad)
        print(f"{'PASS' if not bad else 'FAIL'}  sample {p.name}: {len(bad)} error/warn finding(s)")
        for f in bad:
            print(f"        {f['severity']:5s} {f['rule']:22s} line {f['line']}: {f['message'][:140]}")
    print(f"{len(sample_files()) - sfails}/{len(sample_files())} sample kernels without false positives")
    return 1 if fails or sfails else 0


if __name__ == "__main__":
    sys.exit(main())
