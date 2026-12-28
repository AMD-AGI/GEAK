#!/usr/bin/env python3
# new: MKTV-3. UNPINNED. The dry run of spd_report.py on synthetic logs (``spd_report.py selftest [--keep DIR]``).
"""Synthetic ON / OFF legs for both frameworks and every failure class of spd_report.check: the engaged deployment
PASSes; not engaged (no [mk_guard] line, a refused line, a rank missing), a frozen case running native, a draft
forward in the kernel, an unresolved graph replay, a missing census, an OFF leg that ran the kernel, SPD not on,
acceptance / bench missing each FAIL with that code. ``write_leg`` is also what the tests use."""
import argparse
import json
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import spd_report as R  # noqa: E402

SUPPORT = {"phases": ["decode", "target_verify"], "layers": [1], "tp": [2],
           "cases": [{"phase": "decode", "width": 1, "q_per_req": 1}, {"phase": "decode", "width": 4, "q_per_req": 1},
                     {"phase": "target_verify", "width": 4, "q_per_req": 4},
                     {"phase": "target_verify", "width": 16, "q_per_req": 4}]}
GUARD_ON = ('[mk_guard] {"event": "engaged", "rank": %d, "pid": %d, "framework": "vllm", "fallback": "none", '
            '"ks": "/x/kernel_src"}')
GUARD_REFUSED = ('[mk_guard] {"event": "refused", "rank": %d, "pid": %d, "category": "layout", "reason": "layout: kv '
                 'stride", "fallback": "native"}')
SKIP = '[mk_step] {"event": "skipped", "fallback": "native", "layer": "MkX", "reason": "%s", "step": %s}'
ACCEPT = {"vllm": ("INFO 12-23 10:00:%02d [metrics.py:91] SpecDecoding metrics: Mean acceptance length: %.2f, "
                   "Accepted throughput: 10.1 tokens/s, Drafted throughput: 30.0 tokens/s, Accepted: %d tokens, "
                   "Drafted: %d tokens, Per-position acceptance rate: 0.700, 0.450, 0.200"),
          "sglang": ("[2026-12-23 10:00:%02d TP0] Decode batch. #running-req: 4, #token: 9000, token usage: 0.02, "
                     "accept len: %.2f, accept rate: 0.40, cuda graph: True, gen throughput (token/s): 210.5")}


def rec(rank, kind, R_, T, Q, graph, kc, count=1, resolved=True, why=None, fw="vllm"):
    return {"schema": R.RECORD_SCHEMA, "fw": fw, "pid": 1000 + rank, "rank": rank, "kind": kind, "R": R_, "T": T,
            "Q": Q, "graph": graph, "kernel_calls": kc, "resolved": resolved, "why": why, "count": count}


def good_records(on, fw="vllm", tp=2, q=4):
    k = 1 if on else 0
    out = []
    for r in range(tp):
        out += [rec(r, "prefill", 1, 512, None, "eager", 0, 8, fw=fw),
                rec(r, "decode", 1, 1, 1, "capture", k, 1, fw=fw),
                rec(r, "decode", 1, 1, 1, "replay", k, 40, fw=fw),
                rec(r, "target_verify", 1, q, q, "capture", k, 1, fw=fw),
                rec(r, "target_verify", 1, q, q, "replay", k, 120, fw=fw),
                rec(r, "target_verify", 4, 4 * q, q, "replay", k, 300, fw=fw),
                rec(r, "draft", 1, 1, 1, "replay", 0, 360, fw=fw),
                rec(r, "draft", 4, 8, 2, "eager", 0, 50, fw=fw),
                rec(r, "mixed", 3, 70, None, "eager", 0, 4, fw=fw)]
    return out


def write_leg(d, name, fw="vllm", records=None, guard=None, accept=2.4, bench=(1, 2, 4), skips=(), tp=2,
              timing_guard=None):
    """Writes <d>/<name>/{census/census.<pid>.jsonl, server.log, timing.log, bench.jsonl}; returns the paths.
    ``timing_guard``: the timing lifecycle's [mk_guard] lines (default: the census one's)."""
    root = os.path.join(d, name)
    cen = os.path.join(root, "census")
    os.makedirs(cen, exist_ok=True)
    by_pid = {}
    for r in records or []:
        by_pid.setdefault(r["pid"], []).append(r)
    for pid, rs in by_pid.items():
        with open(os.path.join(cen, f"census.{pid}.jsonl"), "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rs))
    lines = ["INFO starting server"]
    for g in guard or []:
        lines.append(g)
    for why, st in skips:
        lines.append(SKIP % (why, json.dumps(st)))
    if accept is not None:
        for i in range(3):
            lines.append(ACCEPT[fw] % (i, accept, 470, 1200) if fw == "vllm" else ACCEPT[fw] % (i, accept))
    log = os.path.join(root, "server.log")
    with open(log, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    tlog = os.path.join(root, "timing.log")
    with open(tlog, "w") as fh:
        fh.write("\n".join(["INFO timing server"] + list(guard or [] if timing_guard is None else timing_guard)
                           + [ACCEPT[fw] % (0, accept or 2.0, 470, 1200) if fw == "vllm"
                              else ACCEPT[fw] % (0, accept or 2.0)]) + "\n")
    bj = os.path.join(root, "bench.jsonl")
    with open(bj, "w") as fh:
        for c in bench:
            fh.write(json.dumps({"max_concurrency": c, "median_itl_ms": 20.0 + c, "median_tpot_ms": 9.0 + c,
                                 "output_throughput": 100.0 * c}) + "\n")
    return {"census": cen, "log": log, "bench": bj, "timing-log": tlog}


def run(d, on, off, fw="vllm", tp=2, q=4, aa=None, support=None):
    sp = os.path.join(d, "support.json")
    with open(sp, "w") as fh:
        json.dump(SUPPORT if support is None else support, fh)
    argv = ["--framework", fw, "--q", str(q), "--tp", str(tp), "--support", sp, "--out", os.path.join(d, "r.json")]
    for name, L in (("on", on), ("off", off)):
        for k, v in L.items():
            argv += [f"--{name}-{k}", v]
    if aa:
        argv += ["--aa-log", aa["log"], "--aa-bench", aa["bench"]]
    args = _parser().parse_args(argv)
    return R.check(args)


def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework")
    ap.add_argument("--q", type=int)
    ap.add_argument("--tp", type=int)
    ap.add_argument("--support")
    ap.add_argument("--layers-per-rank", type=int, default=None)
    ap.add_argument("--concurrency", default="1,2,4")
    for name in ("on", "off"):
        for k in ("census", "log", "bench", "metrics", "timing-log"):
            ap.add_argument(f"--{name}-{k}", default=None)
    ap.add_argument("--aa-log", default=None)
    ap.add_argument("--aa-bench", default=None)
    ap.add_argument("--out", default=None)
    return ap


def scenarios(fw):
    """[(name, expected codes (empty = PASS), builder(d) -> (on, off))]."""
    g = [GUARD_ON % (r, 1000 + r) for r in range(2)]

    def base(d, on_recs=None, off_recs=None, guard=g, on_kw=None, off_kw=None):
        on = write_leg(d, "on", fw, good_records(True, fw) if on_recs is None else on_recs, guard, **(on_kw or {}))
        off = write_leg(d, "off", fw, good_records(False, fw) if off_recs is None else off_recs, [],
                        **(off_kw or {}))
        return on, off

    def swap(recs, kind, **kw):
        return [dict(r, **kw) if r["kind"] == kind else r for r in recs]
    return [
        ("engaged", set(), lambda d: base(d)),
        ("no_guard_line", {"not_engaged", "timing_not_engaged", "supported_native", "phase_not_engaged"},
         lambda d: base(d, on_recs=good_records(False, fw), guard=[])),
        ("refused", {"not_engaged", "timing_not_engaged", "supported_native", "phase_not_engaged"},
         lambda d: base(d, on_recs=good_records(False, fw), guard=[GUARD_REFUSED % (0, 1000), g[1]])),
        ("rank_missing", {"not_engaged", "timing_not_engaged"}, lambda d: base(d, guard=g[:1])),
        ("verify_native", {"supported_native", "phase_not_engaged"},
         lambda d: base(d, on_recs=swap(good_records(True, fw), "target_verify", kernel_calls=0))),
        ("draft_engaged", {"draft_engaged"},
         lambda d: base(d, on_recs=swap(good_records(True, fw), "draft", kernel_calls=1))),
        ("replay_unresolved", {"census_unresolved", "phase_not_engaged"},
         lambda d: base(d, on_recs=[dict(r, kernel_calls=None, resolved=False) if r["graph"] == "replay" else r
                                    for r in good_records(True, fw)])),
        ("census_missing", {"census_missing"}, lambda d: base(d, on_recs=[])),
        ("off_contaminated", {"off_contaminated"},
         lambda d: base(d, off_recs=good_records(True, fw))),
        ("spd_off", {"spd_not_on", "phase_not_engaged"},
         lambda d: base(d, on_recs=[r for r in good_records(True, fw) if r["kind"] not in ("target_verify", "draft")],
                        off_recs=[r for r in good_records(False, fw) if r["kind"] not in ("target_verify", "draft")])),
        ("acceptance_missing", {"acceptance_missing"}, lambda d: base(d, on_kw={"accept": None})),
        ("bench_missing", {"bench_missing"}, lambda d: base(d, off_kw={"bench": (1, 2)})),
        # review MKTV 3.2-3.6: every one of these PASSed before the fix
        ("no_cases", {"support_cases_missing"}, lambda d: base(d)),
        ("rank1_native", {"supported_native", "phase_not_engaged"},
         lambda d: base(d, on_recs=[dict(r, kernel_calls=0) if r["rank"] == 1 and r["kind"] in ("decode",
                                    "target_verify") else r for r in good_records(True, fw)])),
        ("rank1_census_missing", {"census_rank_missing"},
         lambda d: base(d, on_recs=[r for r in good_records(True, fw) if r["rank"] == 0])),
        ("captures_only", {"spd_not_on", "phase_not_engaged"},
         lambda d: base(d, on_recs=[r for r in good_records(True, fw) if r["graph"] == "capture"
                                    or r["kind"] in ("prefill", "mixed")])),
        ("timing_not_engaged", {"timing_not_engaged"}, lambda d: base(d, on_kw={"timing_guard": []})),
        ("idle_kernel", {"unfrozen_kernel"},
         lambda d: base(d, on_recs=good_records(True, fw) + [rec(0, "idle", None, None, None, "eager", 1, 2, fw=fw)])),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spd_report.py selftest")
    ap.add_argument("--keep", default=None, help="write the synthetic legs and reports under this dir")
    a = ap.parse_args(argv or [])
    root = a.keep or tempfile.mkdtemp(prefix="spd_selftest_")
    bad = []
    try:
        for fw in ("vllm", "sglang"):
            for name, want, build in scenarios(fw):
                d = os.path.join(root, fw, name)
                os.makedirs(d, exist_ok=True)
                on, off = build(d)
                sup = {k: v for k, v in SUPPORT.items() if k != "cases"} if name == "no_cases" else None
                rep = run(d, on, off, fw=fw, support=sup)
                got = {f["code"] for f in rep["failures"]}
                ok = got == want and (rep["status"] == "PASS") == (not want)
                with open(os.path.join(d, "report.txt"), "w") as fh:
                    fh.write(R.table(rep) + "\n")
                print(f"{'ok' if ok else 'BAD':3s} {fw:6s} {name:20s} status {rep['status']:4s} codes {sorted(got)}"
                      + ("" if ok else f" (want {sorted(want)})"))
                if not ok:
                    bad.append((fw, name))
    finally:
        if not a.keep:
            shutil.rmtree(root, ignore_errors=True)
    print(f"SPD_SELFTEST: {'PASS' if not bad else 'FAIL'} ({len(bad)} bad)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
