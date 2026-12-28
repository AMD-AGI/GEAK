#!/usr/bin/env python3
"""The layer author's final report (method tool, unpinned; new). Reads ONLY verdict files -- ``<task>/verdict/ut.json``
and ``<W>/verdict/{contract,direct,optimize,final}.json`` (+ tagged direct rounds) -- and writes ``--out``
(final_report.md) and ``<out without .md>.json`` (``mk.layer_final_report/1``): per stage the verdict path, sha256,
ok / status, the label / stage / reason. It never changes a verdict and never reads agent notes as evidence.

    python3 -B final_report.py --work <W> --task <T> --out <W>/final_report.md

Label: ``ok`` iff the last stage that has a verdict is ok (an Optimize verdict that is not accepted leaves the direct
seed as the deliverable: the handback / final verdict then decides); ``blocked`` when the direct verdict says
blocked; ``failed`` otherwise; ``none`` when no stage after UT has a verdict yet.

``confirmed`` (when the driver says ``--label ok --stage <s>``): the judge's own check-only for the deliverable of
stage ``s`` (ut: ``verify ut-upstream``; contract / direct / handback: ``verify <contract|direct|final> --check-only``,
i.e. the verdict belongs to its lock and the whole upstream chain is unchanged; optimize: the direct deliverable --
an optimize verdict that is not accepted, or none with budget 0, leaves the direct seed as the deliverable). layer_author.js returns ``ok`` only when ``confirmed.ok`` is true.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
STAGES = ("ut", "contract", "direct", "optimize", "final")
SCHEMA = "mk.layer_final_report/1"
JUDGE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                     "judge")


def confirm(work, task, stage):
    """``{"stage", "ok", "detail"}``: the judge's check-only for the driver's stage (read-only; never a verdict)."""
    if JUDGE not in sys.path:
        sys.path.insert(0, JUDGE)
    try:
        import cold_verify as CV
        if stage == "ut":
            code, probs, man = CV.selfcheck()
            probs = probs if code else CV.ut_upstream_problems(task, man)
        else:
            checks = {"contract": ["contract"], "direct": ["direct"], "optimize": ["direct"],
                      "handback": ["final"], "final": ["final"]}.get(stage)
            if checks is None:
                return {"stage": stage, "ok": False, "detail": f"unknown stage {stage}"}
            for s in checks:
                CV.check_only(s, work)
            probs = []
    except Exception as e:  # noqa: BLE001 -- ColdError (not ok / changed / tampered) or anything else: not confirmed
        probs = [f"{type(e).__name__}: {e}"[:600]]
    return {"stage": stage, "ok": not probs, "detail": "; ".join(map(str, probs[:4]))}


def _json(path):
    try:
        with open(path) as fh:
            v = json.load(fh)
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(work, task):
    paths = {"ut": os.path.join(task, "verdict", "ut.json")}
    paths.update({s: os.path.join(work, "verdict", f"{s}.json") for s in STAGES[1:]})
    out = {}
    for s, p in paths.items():
        v = _json(p)
        if v is None:
            continue
        row = {"path": p, "sha256": _sha(p), "ok": v.get("ok") is True, "problems": list(v.get("problems") or [])[:20],
               "warnings": len(v.get("warnings") or []), "judge_signed": v.get("judge_signed"),
               "no_verdict": bool(v.get("no_verdict")), "judge_error": bool(v.get("judge_error"))}
        for k in ("status", "blocked", "layer_tol", "kernel_src_sha", "speedup", "launches_per_layer",
                  "category", "first_failure", "accepted_from", "reached_seed", "walked_back"):
            if k in v:
                row[k] = v[k]
        if s == "optimize" and isinstance(v.get("winner"), dict):
            row["winner"] = {k: v["winner"].get(k) for k in ("label", "commit", "kernel_src_sha", "speedup")}
        if isinstance(v.get("prod_timing"), dict):      # MKPROD: report-only
            row["prod_timing"] = prod_view(v["prod_timing"])
        out[s] = row
    rounds = []
    for p in sorted(glob.glob(os.path.join(work, "verdict", "direct.*.json"))):
        name = os.path.basename(p)[len("direct."):-len(".json")]
        if "." in name:          # direct.<tag>.inputs.json, no_verdict records
            continue
        v = _json(p) or {}
        rounds.append({"tag": name, "path": p, "ok": v.get("ok") is True, "speedup": v.get("speedup"),
                       "category": v.get("category"),
                       "speedup_vs_native_prod": (v.get("prod_timing") or {}).get("speedup_vs_native_prod")})
    return out, rounds


PROD_KEYS = ("status", "why", "speedup_vs_native_prod", "weighted_speedup_vs_native_prod", "speedup_vs_native_run",
             "weighted_speedup_vs_native_run", "native_prod_s", "candidate_prod_s", "native_run_s", "measured",
             "gpu_seconds", "carried_from")


def prod_view(rec):
    """MKPROD: the verdict's report-only production-regime record, as reported (never part of the label)."""
    out = {k: rec.get(k) for k in PROD_KEYS if k in rec}
    pr = rec.get("prod_regime")
    if isinstance(pr, dict):
        out["prod_regime"] = {k: pr.get(k) for k in ("source", "env_set", "env_dropped", "flags_differ")}
    return out


def _x(v):
    return f"{v:.4g}x" if isinstance(v, (int, float)) else "n/a"


def speed_lines(rep):
    """The speed section: which number is which (MKPROD). Empty when no stage has a speed number."""
    rows = []
    for s in ("direct", "optimize", "final"):
        v = rep["verdicts"].get(s) or {}
        sp = ((v.get("winner") or {}).get("speedup") if s == "optimize" else v.get("speedup"))
        pt = v.get("prod_timing")
        if sp is None and not pt:
            continue
        pt = pt or {}
        st = pt.get("status") or "no record"
        rows.append(f"| {s} | {_x(sp if sp is not None else pt.get('speedup_vs_native_run'))} | "
                    f"{_x(pt.get('speedup_vs_native_prod'))} | {st}"
                    f"{(': ' + str(pt['why'])[:160]) if pt.get('why') else ''} |")
    if not rows:
        return []
    return ["", "## Speed", "",
            "- **vs native, run regime**: the gates' deterministic regime (`meta.regime`); what every verdict measured.",
            "- **vs native, production regime**: the same kernel and native timed under the deployed regime "
            "(`prod_timing`, report-only: it never changes ok / problems / the label) -- the comparable deployment "
            "number. Optimize lanes decide against the seed (`perf_baseline`), not against either native.", "",
            "| stage | vs native (run regime) | vs native (production regime) | production leg |",
            "|---|---|---|---|"] + rows


def label_of(verdicts):
    """(label, stage, reason) from the verdicts alone."""
    run = [s for s in STAGES[1:] if s in verdicts]
    if not run:
        ut = verdicts.get("ut")
        if ut and not ut["ok"]:
            return "failed", "ut", "; ".join(ut["problems"][:3]) or "verdict/ut.json not ok"
        return "none", "ut", "no Module B verdict yet"
    d = verdicts.get("direct")
    if d and d.get("blocked"):
        return "blocked", "direct", "; ".join(d["problems"][:3]) or "direct blocked"
    last = run[-1]
    if last == "optimize" and "final" not in verdicts:
        v = verdicts["optimize"]
        return ("ok" if v["ok"] else "failed"), "optimize", (
            f"status {v.get('status')}" + ("" if v["ok"] else ": the direct seed stays the deliverable"))
    v = verdicts[last]
    if v["ok"]:
        return "ok", last, ""
    if v["no_verdict"]:
        return "failed", last, "no_verdict (rerun limit reached)"
    return "failed", last, "; ".join(v["problems"][:3]) or f"verdict/{last}.json not ok"


def render(rep):
    L = [f"# Layer author final report ({rep['label']})", "",
         f"- label: **{rep['label']}**, stage `{rep['stage']}`" + (f", reason: {rep['reason']}" if rep["reason"] else ""),
         f"- task: `{rep['task']}`", f"- work dir: `{rep['work']}`", "",
         "Only the verdict files below decide; the agents' notes are not evidence.", "",
         "| stage | ok | status | sha256 | key figures | problems |", "|---|---|---|---|---|---|"]
    for s in STAGES:
        v = rep["verdicts"].get(s)
        if not v:
            L.append(f"| {s} | — | (no verdict) | | | |")
            continue
        figs = ", ".join(f"{k} {v[k]}" for k in ("layer_tol", "speedup", "launches_per_layer", "accepted_from")
                         if v.get(k) is not None)
        st = v.get("status") or ("blocked" if v.get("blocked") else ("no_verdict" if v["no_verdict"] else ""))
        L.append(f"| {s} | {'yes' if v['ok'] else 'no'} | {st} | `{v['sha256'][:12]}` | {figs} | "
                 f"{len(v['problems'])} |")
    if rep["direct_rounds"]:
        L += ["", "Direct rounds: " + ", ".join(f"{r['tag']} {'PASS' if r['ok'] else 'FAIL'}"
                                                 + (f" {r['speedup']}x" if r.get('speedup') else "")
                                                 + (f" (production regime {_x(r['speedup_vs_native_prod'])})"
                                                    if r.get('speedup_vs_native_prod') is not None else "")
                                                 for r in rep["direct_rounds"])]
    L += speed_lines(rep)
    for s in STAGES:
        v = rep["verdicts"].get(s)
        if v and v["problems"]:
            L += ["", f"## {s} problems", ""] + [f"- {p}" for p in v["problems"]]
    if rep.get("driver"):
        L += ["", "Driver: " + ", ".join(f"{k} {v}" for k, v in rep["driver"].items())]
    if rep.get("confirmed"):
        c = rep["confirmed"]
        L += ["", f"Judge check-only at `{c['stage']}`: {'CONFIRMED' if c['ok'] else 'NOT CONFIRMED: ' + c['detail']}"]
    unsigned = [s for s, v in rep["verdicts"].items() if v.get("judge_signed") is False]
    if unsigned:
        L += ["", f"Note: verdicts of an unsigned judge manifest: {unsigned}."]
    return "\n".join(L) + "\n"


def report(work, task, out, driver=None, confirmed=None):
    work, task, out = (os.path.abspath(p) for p in (work, task, out))
    verdicts, rounds = collect(work, task)
    label, stage, reason = label_of(verdicts)
    rep = {"schema": SCHEMA, "label": label, "stage": stage, "reason": reason, "task": task, "work": work,
           "verdicts": verdicts, "direct_rounds": rounds,
           "kernel_src_sha": ((verdicts.get("final") or {}).get("kernel_src_sha")
                              or ((verdicts.get("optimize") or {}).get("winner") or {}).get("kernel_src_sha")
                              or (verdicts.get("direct") or {}).get("kernel_src_sha")),
           "layer_tol": (verdicts.get("contract") or {}).get("layer_tol"),
           # the driver's own label (orchestration, e.g. weak_controls / no agent result): recorded next to the
           # verdict-derived label, never instead of it
           "driver": driver or None, "confirmed": confirmed}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        fh.write(render(rep))
    jpath = (out[:-3] if out.endswith(".md") else out) + ".json"
    with open(jpath, "w") as fh:
        json.dump(rep, fh, indent=1, sort_keys=True)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--stage", default="")
    ap.add_argument("--reason", default="")
    a = ap.parse_args(argv)
    drv = {k: v for k, v in (("label", a.label), ("stage", a.stage), ("reason", a.reason)) if v}
    conf = confirm(os.path.abspath(a.work), os.path.abspath(a.task), a.stage) if a.label == "ok" and a.stage else None
    rep = report(a.work, a.task, a.out or os.path.join(a.work, "final_report.md"), drv, confirmed=conf)
    print(json.dumps({k: rep.get(k) for k in ("label", "stage", "reason", "confirmed")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
