#!/usr/bin/env python3
# new: MKDRAFT2 (method tool, unpinned): the drafter census block of judge/draft_accept.py from an M3 census pass
"""draft_census.py --arm ARM.json --server-log L --support SUPPORT.json --tp TP --out CENSUS.json

ARM.json: an arm file of accept_client.py ``run --census-dir`` (its ``census_delta``: the census records of that
arm's own requests); the output is ``bound`` to that run. Every rank seen (census or ``[mk_guard]`` lines) is
written, so a TP group larger than ``--tp`` shows (the judge then refuses the rank set).

Reads the ``mk.spd_census/1`` records of a census pass (tools/spd_census/census_hook.py) and the server log's
``[mk_guard]`` lines (same reading as spd_report.engagement) and writes, per TP rank:
``{"engaged": bool, "draft_steps": n, "kernel_steps": k, "unresolved": u, "other_draft": o}``:
  draft_steps   serving (not capture) draft forwards whose shape is a frozen drafter case of SUPPORT.json:
                draft_extend (T = R x Q, Q as frozen) or draft_decode (T = R), R and T as frozen;
  kernel_steps  of those, the ones the census saw enter the kernel (kernel_calls >= 1 AND resolved); an unresolved
                graph replay is never counted as kernel;
  other_draft   draft forwards of other shapes (reported; native by design).
Only use it for an arm whose TARGET runs native (REF / REF2 / DRF): then every ``[mk_guard]`` line is the drafter's.
A rank with no census record is written with 0 steps (the judge then says no_verdict).
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPD = os.path.join(HERE, "..", "spd_census", "spd_report.py")


def _spd():
    s = importlib.util.spec_from_file_location("_mk_spd_report", SPD)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def frozen(support, spd):
    """{(phase, T, Q)} of the drafter's support.json, draft phases only (UsageError when it holds none)."""
    cs = {c for c in spd.support_cases(support) if c[0] in ("draft_extend", "draft_decode")}
    if not cs:
        raise spd.UsageError("support.json declares no draft_extend / draft_decode case: not a drafter hand-back")
    return cs


def classify(r, cases):
    """'extend' / 'decode' for a frozen-shape draft forward record, else None."""
    try:
        R, T = int(r.get("R")), int(r.get("T"))
    except (TypeError, ValueError):
        return None
    if R < 1:
        return None
    if T % R == 0 and T // R >= 2 and ("draft_extend", T, T // R) in cases:
        return "extend"
    if T == R and ("draft_decode", T, 1) in cases:
        return "decode"
    return None


def build(census_dir, log_text, support, tp, recs=None):
    """The census block; ``recs`` (an arm's ``census_delta``) instead of ``census_dir`` makes it ``bound``."""
    spd = _spd()
    cases = frozen(support, spd)
    bound = recs is not None
    if recs is None:
        recs, bad = spd.read_census(census_dir)
    else:
        recs, bad = [r for r in recs if isinstance(r, dict) and r.get("schema") == spd.RECORD_SCHEMA], 0
    eng = spd.engagement(log_text, world=tp)
    seen = {r.get("rank") for r in recs if isinstance(r.get("rank"), int)} | \
        {int(k) for k in eng["ranks"] if str(k).isdigit()}
    out = {"ranks": {}, "bad_lines": bad, "engagement": eng["verdict"], "cases": sorted(map(list, cases)),
           "bound": bound}
    for rank in sorted(set(range(tp)) | seen):
        row = {"engaged": eng["verdict"] == "engaged" and eng["ranks"].get(str(rank)) == "engaged",
               "draft_steps": 0, "kernel_steps": 0, "unresolved": 0, "other_draft": 0, "run_draft_forwards": 0}
        for r in recs:
            if r.get("rank") != rank or r.get("kind") != "draft" or r.get("graph") == "capture":
                continue
            n = spd._count(r)
            row["run_draft_forwards"] += n
            if classify(r, cases) is None:
                row["other_draft"] += n
                continue
            row["draft_steps"] += n
            if r.get("resolved") is False:
                row["unresolved"] += n
            elif isinstance(r.get("kernel_calls"), int) and r["kernel_calls"] >= 1:
                row["kernel_steps"] += n
        out["ranks"][str(rank)] = row
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--arm", help="an accept_client arm file with census_delta (bound to that run)")
    g.add_argument("--census-dir", help="a whole census pass (NOT bound to a run: the judge refuses it)")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--support", required=True)
    ap.add_argument("--tp", required=True, type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    recs = None
    if a.arm:
        arm = json.load(open(a.arm))
        if "census_delta" not in arm:
            raise SystemExit(f"{a.arm}: no census_delta (run accept_client run --census-dir)")
        recs = arm["census_delta"]
    res = build(a.census_dir, open(a.server_log, errors="replace").read(), json.load(open(a.support)), a.tp, recs)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res["ranks"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
