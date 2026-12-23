#!/usr/bin/env python3
"""A candidate's measured UT ratios as InferaSim kernel speedups, applied only to the served
time the UT cases cover.

    python3 speedups.py --kernels kernels.json --opmap opmap.json \
        --task fused_moe=<task>/run/ut_result.json [--task ...] \
        --out speedups.json [--coverage-out coverage.json]

For every task and phase the op map names:
  ratio       sum(calls x baseline_ms) / sum(calls x optimized_ms) over the receipt's included
              per-case rows of that phase (time-weighted, not a geomean)
  served_ms   the task's profile kernels' device time in that phase (kernels.json points:
              instances x us_per_instance)
  coverage    the op map's stated value (with its source), else min(1, UT baseline time /
              served_ms) when that ratio lies in BASIS_BAND; outside it the UT and profile time
              bases disagree (eager vs graph replay, warm vs cold cache, other callers of the
              kernel) and coverage is unknown until stated
  effective   1 / ((1 - coverage) + coverage / ratio), written for each simulator operation the
              op map lists for that phase; the uncovered part keeps its time
A phase with unknown coverage or no timed case gets no entry and is reported. Two tasks
mapping the same operation is an error: time them as one task. Parts the simulator cannot
price are listed with --escalate and carried into the coverage report. Stdlib only.

Op map (`geakx.project.opmap/v1`), written for the campaign:
  {"tasks": {"<task>": {"kernels": ["<kernels.json id>", ...],
                         "phases": {"decode": {"ops": [{"op": "...", "pool": "engine",
                                                         "dims": {...}, "ranges": {...}}],
                                               "coverage": 0.8, "coverage_source": "..."}}}},
   "calibration": [...]}   (read by calibration.py)
"""
import argparse
import json
import math

BASIS_BAND = (0.8, 1.25)   # outside it, the UT/profile time bases disagree enough to say so


def read(path):
    with open(path) as f:
        return json.load(f)


def served_ms(kernels_doc, ids):
    found = {k["id"]: k for k in kernels_doc.get("kernels", [])}
    missing = [i for i in ids if i not in found]
    if missing:
        raise SystemExit("kernels.json has no kernel %s" % ", ".join(missing))
    out = {}
    for i in ids:
        for p in found[i].get("points", []):
            ms = (p.get("instances") or 0) * (p.get("us_per_instance") or 0) / 1000.0
            out[p["phase"].lower()] = out.get(p["phase"].lower(), 0.0) + ms
    return out


def timed(receipt, path):
    if receipt.get("validation_mode") != "performance" or not receipt.get("performance_measured"):
        raise SystemExit("%s is not a performance-mode UT receipt" % path)
    timing = (receipt.get("gates") or {}).get("timing") or {}
    if not timing.get("ok"):
        raise SystemExit("%s: timing gate did not pass" % path)
    per = {}
    for row in (timing.get("aggregate") or {}).get("per_case", []):
        if not row.get("included"):
            continue
        phase = str(row.get("regime", "")).lower()
        calls = row.get("calls") or 0.0
        agg = per.setdefault(phase, {"cases": 0, "baseline_ms": 0.0, "optimized_ms": 0.0})
        agg["cases"] += 1
        agg["baseline_ms"] += calls * row["baseline_ms"]
        agg["optimized_ms"] += calls * row["optimized_ms"]
    return per


def key(op):
    return (op["op"], op.get("pool"), json.dumps(op.get("dims") or {}, sort_keys=True),
            json.dumps(op.get("ranges") or {}, sort_keys=True))


def build(kernels_doc, opmap, receipts):
    entries, report, owner = [], {}, {}
    for task, path in receipts.items():
        spec = (opmap.get("tasks") or {}).get(task)
        if spec is None:
            raise SystemExit("op map has no task %s" % task)
        served = served_ms(kernels_doc, spec.get("kernels") or [])
        per = timed(read(path), path)
        rows = {}
        for phase, pspec in (spec.get("phases") or {}).items():
            phase = phase.lower()
            t = per.get(phase)
            row = {"ops": [o["op"] for o in pspec.get("ops", [])], "served_ms": served.get(phase, 0.0)}
            rows[phase] = row
            if not t or t["optimized_ms"] <= 0:
                row.update(status="untimed", coverage_source="unknown")
                continue
            ratio = t["baseline_ms"] / t["optimized_ms"]
            row.update(ut_cases=t["cases"], ut_baseline_ms=t["baseline_ms"], ut_ratio=ratio)
            if pspec.get("coverage") is not None:
                cov = float(pspec["coverage"])
                if not 0.0 < cov <= 1.0 or not pspec.get("coverage_source"):
                    raise SystemExit("%s/%s: a stated coverage needs 0 < c <= 1 and a coverage_source" % (task, phase))
                row.update(coverage=cov, coverage_source="stated: " + pspec["coverage_source"])
            elif row["served_ms"] > 0:
                raw = t["baseline_ms"] / row["served_ms"]
                row["ut_over_served"] = raw
                if not BASIS_BAND[0] <= raw <= BASIS_BAND[1]:
                    row.update(status="basis_mismatch", coverage_source="unknown",
                               note="UT baseline time is %.2fx the profiled served time, so the two time "
                                    "bases differ and coverage cannot be computed; state it in the op map" % raw)
                    continue
                row.update(coverage=min(1.0, raw), coverage_source="computed")
            else:
                row.update(status="unknown_coverage", coverage_source="unknown")
                continue
            eff = 1.0 / ((1.0 - row["coverage"]) + row["coverage"] / ratio)
            row.update(status="applied", effective_ratio=eff)
            for op in pspec.get("ops", []):
                k = key(op)
                if k in owner:
                    raise SystemExit("%s and %s both map %s; time them as one task" % (owner[k], task, k[0]))
                owner[k] = task
                e = {"op": op["op"], "speedup": round(eff, 6),
                     "source": "%s %s: UT %.4fx over coverage %.3f" % (task, phase, ratio, row["coverage"])}
                for f in ("pool", "kind", "dtype", "dims", "ranges"):
                    if op.get(f):
                        e[f] = op[f]
                entries.append(e)
        for phase in per:
            if phase not in rows:
                rows[phase] = {"status": "unmapped_phase", "coverage_source": "unknown",
                               "note": "timed in the UT but the op map names no operation; not credited"}
        report[task] = rows
    for row in (r for t in report.values() for r in t.values()):
        for k, v in list(row.items()):
            if isinstance(v, float) and math.isfinite(v):
                row[k] = round(v, 6)
    return {"schema": "inferasim.kernel_speedups", "version": 1, "entries": entries}, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kernels", required=True, help="profile kernels.json")
    ap.add_argument("--opmap", required=True)
    ap.add_argument("--task", action="append", default=[], metavar="NAME=UT_RESULT",
                    help="a task the candidate changes and its performance receipt")
    ap.add_argument("--escalate", action="append", default=[], metavar="TEXT",
                    help="a part of the candidate the simulator cannot price (measure it individually)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--coverage-out")
    a = ap.parse_args(argv)
    receipts = dict(t.split("=", 1) for t in a.task)
    if not receipts and not a.escalate:
        raise SystemExit("name at least one --task or --escalate")
    doc, report = build(read(a.kernels), read(a.opmap), receipts)
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    cov = {"tasks": report, "escalated": a.escalate}
    if a.coverage_out:
        with open(a.coverage_out, "w") as f:
            json.dump(cov, f, indent=1)
    print(json.dumps(cov, indent=1))


if __name__ == "__main__":
    main()
