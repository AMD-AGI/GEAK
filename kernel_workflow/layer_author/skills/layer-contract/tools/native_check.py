#!/usr/bin/env python3
"""native_check.py -- record the native stage on judge-drawn inputs (layer-contract §3, decision N-5; method tool,
unpinned). The judge (contract_finish.native_check_problems) validates ``CONTRACT/native_check.json``: it must belong
to the current ``ref_stages.py`` (sha), name stages of stages.json, be consistent (``ok`` iff ``max_err <= tol``), and
carry a ``residual`` for any stage over its tol. Missing = a warning; inconsistent / stale = a Contract problem.

Your own script (CONTRACT/_work/native_vs_ref.py) runs, for every stage with a discrete numeric step (quantise /
select), ``STAGE_IO[sid]['native']`` and ``STAGE_IO[sid]['ref']`` on random draws (shapes / dtypes of the captured
inputs, several seeds, inside ``L.drawn_inputs(seed)``) under the GPU lock, and measures the error the way the
stage is judged (``rel_err`` below for dense outputs; index sets as sets). Then:

    python3 -B native_check.py record --contract $W/contract --stage <id> --draws <n> --max-err <e> --tol <stage tol> \
        [--residual "<why the disagreement is accepted>"]
    python3 -B native_check.py check --contract $W/contract       # the judge's validation, CPU, prints problems

Re-run (and re-record) after every change of ref_stages.py: a record of another ref_stages.py is a problem.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "judge")
FILE, SCHEMA = "native_check.json", "mk.native_check/1"


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(contract, stage, draws, max_err, tol, residual=""):
    contract = os.path.abspath(contract)
    path = os.path.join(contract, FILE)
    try:
        with open(path) as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        doc = {}
    rs = os.path.join(contract, "ref_stages.py")
    sha = _sha(rs) if os.path.isfile(rs) else None
    if doc.get("ref_stages_sha") != sha:          # another ref_stages.py: the old entries are stale, start over
        doc = {}
    doc.update(schema=SCHEMA, ref_stages_sha=sha)
    doc.setdefault("stages", {})[stage] = {"draws": int(draws), "max_err": float(max_err), "tol": float(tol),
                                           "ok": float(max_err) <= float(tol), "residual": residual or ""}
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return doc


def check(contract):
    sys.path.insert(0, JUDGE)
    import contract_finish as CF
    sj = CF._json(os.path.join(contract, "stages.json"), {}) or {}
    return CF.native_check_problems(os.path.abspath(contract), sj)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--contract", required=True)
    r.add_argument("--stage", required=True)
    r.add_argument("--draws", type=int, required=True)
    r.add_argument("--max-err", type=float, required=True)
    r.add_argument("--tol", type=float, required=True)
    r.add_argument("--residual", default="")
    c = sub.add_parser("check")
    c.add_argument("--contract", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "record":
        doc = record(a.contract, a.stage, a.draws, a.max_err, a.tol, a.residual)
        print(json.dumps(doc["stages"][a.stage]))
        return 0
    probs, warns, _ = check(a.contract)
    for p in probs:
        print(f"problem: {p}")
    for w in warns:
        print(f"warning: {w}")
    print("NATIVE_CHECK: " + ("FAIL" if probs else "OK"))
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
