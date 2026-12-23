#!/usr/bin/env python3
"""The Project module's verdict on `$OUT/projection.json`.

    python3 stages/project/finalize.py

projection.json:
  {"metric": "total_tps_per_gpu",
   "reference": {"name": "...", "measured": 14980.1, "simulated": 15120.4},
   "candidates": [{"name": "...", "reference": "...",
                   "coverage": <speedups.py coverage report: {"tasks": ..., "escalated": [...]}>,
                   "projected_change_pct": 3.1 | null, "reason": "... (when null)",
                   "interactivity_change_pct": ...}]}

ok      the reference is calibrated within params.calibration_tolerance and every candidate
        states its coverage and escalations; a projection that credits a phase of unknown
        coverage is rejected
blocked projection.json is missing
fail    otherwise
The projection orders and bundles candidates; it is not a serving gain (Evaluate owns that).
"""
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_shared"))
from emit_result import emit, read_json  # noqa: E402

DEFAULTS = HERE.parents[1] / "config" / "default.json"


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def problems(doc, tolerance):
    out = []
    ref = doc.get("reference") or {}
    meas, sim = ref.get("measured"), ref.get("simulated")
    if not (number(meas) and number(sim) and meas > 0 and sim > 0):
        return ["reference needs positive measured and simulated values of %s" % doc.get("metric")], None
    err = sim / meas - 1.0
    if abs(err) > tolerance:
        out.append("reference %s simulated %.1f vs measured %.1f (%+.1f%%) is outside the "
                   "calibration tolerance %.1f%%" % (ref.get("name"), sim, meas, 100 * err, 100 * tolerance))
    cands = doc.get("candidates")
    if not isinstance(cands, list):
        return out + ["candidates must be a list"], err
    for c in cands:
        name = c.get("name", "?")
        cov = c.get("coverage")
        if not isinstance(cov, dict) or not isinstance(cov.get("tasks"), dict) or "escalated" not in cov:
            out.append("%s: coverage must be the speedups.py report (tasks and escalated)" % name)
            continue
        proj = c.get("projected_change_pct")
        if proj is None:
            if not c.get("reason"):
                out.append("%s: a null projection needs a reason" % name)
            continue
        if not number(proj):
            out.append("%s: projected_change_pct must be a number or null" % name)
        for task, phases in cov["tasks"].items():
            for phase, row in phases.items():
                if row.get("status") == "applied" and row.get("coverage_source") == "unknown":
                    out.append("%s: %s/%s credits a phase whose coverage is unknown" % (name, task, phase))
    return out, err


def main():
    out = os.environ.get("OUT")
    params = read_json(os.environ["PARAMS"]) if os.environ.get("PARAMS") else {}
    defaults = read_json(str(DEFAULTS)).get("stages", {}).get("project", {}).get("params", {})
    tolerance = params.get("calibration_tolerance", defaults.get("calibration_tolerance"))
    path = Path(out or ".") / "projection.json"
    if not out or not path.is_file():
        return emit(status="blocked", artifacts={},
                    notes="no projection.json in $OUT; nothing to judge")
    if not number(tolerance):
        return emit(status="blocked", artifacts={"projection": "projection.json"},
                    notes="no calibration_tolerance in PARAMS or config/default.json")
    doc = json.loads(path.read_text())
    found, err = problems(doc, tolerance)
    artifacts = {"projection": "projection.json"}
    if (Path(out) / "REPORT.md").is_file():
        artifacts["report"] = "REPORT.md"
    metrics = {"candidates": len(doc.get("candidates") or [])}
    if err is not None:
        metrics["calibration_error_pct"] = round(100 * err, 3)
    if found:
        return emit(status="fail", artifacts=artifacts, metrics=metrics, notes="; ".join(found))
    return emit(status="ok", artifacts=artifacts, metrics=metrics,
                notes="projections order and bundle candidates; only Evaluate admits a gain")


if __name__ == "__main__":
    sys.exit(main())
