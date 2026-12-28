#!/usr/bin/env python3
# new: MKTV-3 (M3 SPD-on deployment check, REPORT-ONLY). UNPINNED tool (stdlib only); never imported by a judge.
"""spd_report.py -- the SPD-on deployment check (PLAN M3): one deployment served with speculative decoding ON, the
monokernel ON and OFF; per step kind how many forwards ran the kernel / native and why, acceptance length, ITL / TPOT
and derived step time at concurrency 1, 2, 4. REPORT-ONLY: the result never feeds a gate, a verdict or routing; the
check itself has a status, and "not engaged" is a FAIL of the check, never a pass.

Inputs (per leg ``on`` / ``off``; the runbook $T/scratch/mkmtp/M3_RUNBOOK.md says how each is produced):
  --census DIR        the census pass's files (``census_hook.py``: ``census.<pid>.jsonl``, aggregated
                      ``mk.spd_census/1`` records of every process, target and draft, with a ``count``)
  --log FILE          the census pass's server log (``[mk_guard] {...}`` engagement lines, ``[mk_step] {...}`` skipped
                      lines, the framework's speculative-decoding acceptance lines)
  --timing-log FILE   the timing pass's server log(s) (its own ``[mk_guard]`` lines: the ON timing numbers count only
                      when that lifecycle engaged; acceptance of the timed runs)
  --bench FILE        the timing pass's bench_e2e result JSONL (``max_concurrency``, ``median_itl_ms``,
                      ``median_tpot_ms``, ``output_throughput``)
  --metrics FILE      optional: a scrape of vLLM's /metrics (spec-decode counters)
plus ``--support support.json`` (phases / cases / layers of the hand-back; cases in the hand-back form
``{"phase", "width", "q_per_req"}``), ``--framework vllm|sglang``, ``--q Q``, ``--tp N``. ``--aa-log`` / ``--aa-bench``:
an optional second OFF timing leg (native vs native) for the acceptance noise.

Census records (census_hook.flush): ``{"schema", "fw", "pid", "rank", "kind", "R", "T", "Q", "graph",
"kernel_calls", "resolved", "why", "count"}``; ``kind`` in decode / target_verify / draft / prefill / mixed / idle /
unknown; ``graph`` eager / capture / replay; ``kernel_calls`` = ``mk_runtime.guard.call`` kernel paths that returned
during the forward (eager / capture) or the capture-time count of the same graph key (replay); ``resolved`` False when
neither exists.

Check (``status`` FAIL on any; ``failures`` lists every one with counts and the first examples):
  support_cases_missing  support.json gives no frozen (phase, T, Q) for a declared target phase
  census_missing      the ON leg wrote no census record (hook not loaded: nothing is known, never a pass)
  census_rank_missing a TP rank without census records (or a rank outside the group) in a leg
  not_engaged         the census ON log: no ``[mk_guard] engaged`` line, any ``refused`` line, a TP rank without one
  timing_not_engaged  the same for the timing ON log
  supported_native    a target forward of a frozen (phase, T, Q), on ANY rank, with fewer kernel calls than the layers
                      it covers (``--layers-per-rank``, default len(support.layers))
  phase_not_engaged   a rank where no serving (non-capture) target_verify forward of a frozen case ran the kernel
  census_unresolved   a forward whose kernel path is unknown (graph replay without a capture record, kind unknown)
  draft_engaged       a draft forward entered the kernel
  unfrozen_kernel     a prefill / mixed / idle / unknown forward entered the kernel
  off_contaminated    an OFF leg has a ``[mk_guard]`` line (census or timing log) or a kernel call
  spd_not_on          a rank without serving target_verify or draft forwards: speculative decoding did not run
  acceptance_missing  no acceptance length parsed for a leg's census log
  bench_missing       a concurrency of ``--concurrency`` (default 1,2,4) without a bench result in a leg
Reported, not checked: per kind on the census rank (rank 0) forwards / kernel / native / partial / unresolved with the
native reasons, per-rank record counts; acceptance length ON vs OFF (census and timing logs; vLLM token-weighted from
the logged Accepted / Drafted counts, or the /metrics counters; relative change; inside the A/A spread when given);
ITL / TPOT / throughput per concurrency and the ON / OFF ratios; step time ~= median TPOT x mean acceptance length
(derived: one engine step emits about ``acceptance length`` tokens per request).

  python3 -B spd_report.py --framework vllm --q 4 --tp 2 --support S.json \\
      --on-census D1 --on-log L1 --on-timing-log TL1 --on-bench B1 [--on-metrics M1] \\
      --off-census D0 --off-log L0 --off-timing-log TL0 --off-bench B0 [--aa-log L2 --aa-bench B2] --out report.json
  python3 -B spd_report.py selftest [--keep DIR]           # synthetic legs: PASS and every failure code
Exit 0 PASS, 1 FAIL, 2 usage error.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True
SCHEMA = "mk.spd_census_report/1"
RECORD_SCHEMA = "mk.spd_census/1"
KINDS = ("decode", "target_verify", "draft", "mixed", "prefill", "idle", "unknown")
TARGET_KINDS = ("decode", "target_verify")
ENGAGE_TAG = "[mk_guard] "        # == mk_runtime.guard.ENGAGE_TAG
STEP_TAG = "[mk_step] "           # == mk_runtime.step.LOG_TAG + " "
CONCURRENCY = (1, 2, 4)
EXAMPLES = 3

# acceptance-length lines (the framework's own periodic log); each pattern: (framework, regex, kind of value)
#   vLLM v1 spec-decode metrics logger (vllm@5d35ce393 vllm/v1/spec_decode/metrics.py:121-127):
#     "SpecDecoding metrics: Mean acceptance length: 2.35, Accepted throughput: ..., Drafted throughput: ...,
#      Accepted: 470 tokens, Drafted: 1200 tokens, Per-position acceptance rate: 0.700, 0.420, 0.230, ..."
#   SGLang ca4bedfffa decode log (managers/scheduler_components/metrics_reporter.py:1002):
#     "Decode batch ... accept len: 3.12, accept rate: 0.52, [block accept len: ..., ]..." (block accept len ignored)
ACCEPT_PATTERNS = {
    "vllm": [re.compile(r"Mean acceptance length:\s*([0-9.]+).*?Accepted:\s*(\d+)\s*tokens,\s*Drafted:\s*(\d+)\s*tokens"),
             re.compile(r"Mean acceptance length:\s*([0-9.]+)")],
    "sglang": [re.compile(r"(?<!block )accept len:\s*([0-9.]+)")],
}
# vLLM /metrics (Prometheus text): counters whose ratio is the mean acceptance length (1 + accepted / drafts)
METRIC_DRAFTS = re.compile(r"^vllm:spec_decode_num_drafts(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$")
METRIC_ACCEPTED = re.compile(r"^vllm:spec_decode_num_accepted_tokens(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$")


class UsageError(ValueError):
    pass


# -- inputs --------------------------------------------------------------------------------------------------------------

def read_census(d):
    """Every ``mk.spd_census/1`` record under ``d`` (``census.*.jsonl``); unparsable lines are counted."""
    recs, bad = [], 0
    for p in sorted(glob.glob(os.path.join(d, "census.*.jsonl"))) if d and os.path.isdir(d) else []:
        with open(p, errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if isinstance(r, dict) and r.get("schema") == RECORD_SCHEMA:
                    recs.append(r)
    return recs, bad


def _tagged(text, tag):
    dec = json.JSONDecoder()
    out = []
    for raw in str(text or "").splitlines():
        i = raw.find(tag + "{")
        if i < 0:
            continue
        try:
            d, _ = dec.raw_decode(raw[i + len(tag):])
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def engagement(text, world=None):
    """``mk_runtime.guard.parse_engagement``'s reading of the ``[mk_guard]`` lines (same rules, stdlib copy:
    verdict engaged / refused / no_line / partial)."""
    lines = [d for d in _tagged(text, ENGAGE_TAG) if d.get("event") in ("engaged", "refused")]
    ranks = {}
    for d in lines:
        key = d.get("rank") if d.get("rank") is not None else f"pid{d.get('pid')}"
        ranks[key] = "refused" if d["event"] == "refused" or ranks.get(key) == "refused" else "engaged"
    refused = [d for d in lines if d["event"] == "refused"]
    missing = [r for r in range(int(world)) if r not in ranks] if world else []
    if not lines:
        verdict = "no_line"
    elif refused:
        verdict = "refused"
    else:
        verdict = "partial" if missing else "engaged"
    return {"verdict": verdict, "n_lines": len(lines), "ranks": {str(k): v for k, v in ranks.items()},
            "missing_ranks": missing, "reasons": list(dict.fromkeys(str(d.get("reason")) for d in refused))}


def skipped(text):
    """``[mk_step] skipped`` lines: {(step tuple or None): [reasons]} (one line per (layer instance, step shape))."""
    out = {}
    for d in _tagged(text, STEP_TAG):
        if d.get("event") != "skipped":
            continue
        st = tuple(d["step"]) if isinstance(d.get("step"), list) else None
        out.setdefault(st, [])
        if d.get("reason") not in out[st]:
            out[st].append(d.get("reason"))
    return out


def acceptance(text, fw, metrics_text=None, q=None):
    """``{"mean", "source", "n_lines", "accepted", "drafted"}``: vLLM: the token-weighted mean over the logged
    intervals (Accepted / Drafted counts) when present, else the mean of the logged means; with a /metrics scrape the
    counters' 1 + accepted / drafts wins. SGLang: the mean of the logged ``accept len`` values. None when absent."""
    vals, acc, drafted = [], 0, 0
    pats = ACCEPT_PATTERNS.get(fw) or []
    for raw in str(text or "").splitlines():
        for i, rx in enumerate(pats):
            m = rx.search(raw)
            if not m:
                continue
            vals.append(float(m.group(1)))
            if fw == "vllm" and i == 0:
                acc += int(m.group(2))
                drafted += int(m.group(3))
            break
    out = None
    if vals:
        mean, how = sum(vals) / len(vals), "mean of the logged interval means"
        if fw == "vllm" and acc and drafted and q and int(q) > 1:
            # drafted tokens = drafts x (Q - 1): the token-weighted mean is 1 + accepted / drafts
            mean, how = 1.0 + acc * (int(q) - 1) / drafted, "token-weighted (1 + accepted x (Q-1) / drafted)"
        out = {"mean": mean, "how": how, "source": "log", "n_lines": len(vals), "accepted": acc or None,
               "drafted": drafted or None}
    if metrics_text:
        nd = na = None
        for line in str(metrics_text).splitlines():
            m = METRIC_DRAFTS.match(line.strip())
            if m:
                nd = (nd or 0.0) + float(m.group(1))
            m = METRIC_ACCEPTED.match(line.strip())
            if m:
                na = (na or 0.0) + float(m.group(1))
        if nd:
            out = dict(out or {}, mean=1.0 + (na or 0.0) / nd, source="metrics", drafts=nd, accepted_tokens=na)
    return out


def read_bench(path):
    """{concurrency: {median_itl_ms, median_tpot_ms, output_throughput, ...}} from a result JSONL (last line wins)."""
    out = {}
    if not path or not os.path.isfile(path):
        return out
    with open(path, errors="replace") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict):
                continue
            c = r.get("max_concurrency", r.get("concurrency"))
            try:
                c = int(c)
            except (TypeError, ValueError):
                continue
            out[c] = {k: r.get(k) for k in ("median_itl_ms", "median_tpot_ms", "mean_itl_ms", "mean_tpot_ms",
                                            "output_throughput", "median_ttft_ms", "completed") if k in r}
    return out


def support_cases(support):
    """{(phase, T, Q)} of support.json ``cases`` (the hand-back form ``{"phase", "width", "q_per_req"}``,
    handback_check.support_cases / mt_cases.support_cases; also ``{"phase", "T", "Q"}`` and ``[phase, T, Q]``). Without
    ``cases`` (a decode-only hand-back writes none): ``("decode", w, 1)`` for every ``widths`` entry when ``phases`` is
    decode only. UsageError on a case it cannot read (never a silently empty set)."""
    out = set()
    cs = support.get("cases")
    if cs is None:
        ph = [str(p) for p in support.get("phases") or []]
        if ph == ["decode"]:
            return {("decode", int(w), 1) for w in support.get("widths") or []}
        return set()
    for c in cs:
        try:
            if isinstance(c, dict):
                T = c.get("width", c.get("T"))
                Q = c.get("q_per_req", c.get("Q", 1))
                out.add((str(c["phase"]), int(T), int(Q)))
            else:
                out.add((str(c[0]), int(c[1]), int(c[2])))
        except (KeyError, TypeError, ValueError, IndexError):
            raise UsageError(f"support.json case {c!r} is not {{phase, width, q_per_req}}") from None
    return out


def census(recs, cases, layers_per_rank, rank=0):
    """Per kind on ``rank``: forwards, kernel / native / partial / unresolved counts, native reasons. Every rank:
    ``fails`` (supported_native, census_unresolved, draft_engaged, unfrozen_kernel) and ``per_rank`` (records,
    serving target_verify / draft forwards, kernel forwards per frozen phase)."""
    by = {k: {"forwards": 0, "kernel": 0, "native": 0, "partial": 0, "unresolved": 0, "why": {}, "shapes": {}}
          for k in KINDS}
    fails = {"supported_native": [], "census_unresolved": [], "draft_engaged": [], "unfrozen_kernel": []}
    ranks = sorted({r.get("rank") for r in recs}, key=lambda x: (x is None, x))
    use = rank if rank in ranks else (ranks[0] if ranks else None)
    per_rank = {}
    for r in recs:
        kind = r.get("kind") if r.get("kind") in KINDS else "unknown"
        kc = r.get("kernel_calls")
        n = _count(r)
        resolved = bool(r.get("resolved")) and isinstance(kc, int)
        pr = per_rank.setdefault(r.get("rank"), {"records": 0, "serving_verify": 0, "serving_draft": 0,
                                                 "kernel_by_phase": {}})
        pr["records"] += n
        serving = r.get("graph") != "capture"
        if serving and kind == "target_verify":
            pr["serving_verify"] += n
        if serving and kind == "draft":
            pr["serving_draft"] += n
        if kind == "draft" and isinstance(kc, int) and kc > 0:
            fails["draft_engaged"].append(r)
        if kind in ("prefill", "mixed", "idle", "unknown") and isinstance(kc, int) and kc > 0:
            fails["unfrozen_kernel"].append(r)
        if (not resolved or kind == "unknown") and kind != "idle":
            fails["census_unresolved"].append(r)
        if resolved and kind in TARGET_KINDS and (kind, r.get("T"), r.get("Q")) in cases:
            if kc < layers_per_rank:
                fails["supported_native"].append(r)
            elif serving:
                pr["kernel_by_phase"][kind] = pr["kernel_by_phase"].get(kind, 0) + n
        if r.get("rank") != use:
            continue
        b = by[kind]
        b["forwards"] += n
        shape = f"{kind} T{r.get('T')} R{r.get('R')} Q{r.get('Q')} {r.get('graph')}"
        b["shapes"][shape] = b["shapes"].get(shape, 0) + n
        if not resolved:
            b["unresolved"] += n
            continue
        if kc <= 0:
            b["native"] += n
            why = r.get("why") or _why(kind, r, cases)
            b["why"][why] = b["why"].get(why, 0) + n
        elif kc < layers_per_rank:
            b["partial"] += n
        else:
            b["kernel"] += n
    return by, fails, use, per_rank


def _count(r):
    try:
        n = int(r.get("count", 1))
    except (TypeError, ValueError):
        n = 1
    return max(n, 1)


def _total(rs):
    return sum(_count(r) for r in rs)


def _why(kind, r, cases):
    if kind == "draft":
        return "draft forward (native by design: the kernel covers target layers only)"
    if kind in ("prefill", "mixed", "idle"):
        return f"{kind}: not a frozen phase"
    if kind in TARGET_KINDS and (kind, r.get("T"), r.get("Q")) not in cases:
        return f"{kind} T {r.get('T')} Q {r.get('Q')}: not a frozen case"
    return "unexplained (a frozen case that ran native)"


# -- the check -----------------------------------------------------------------------------------------------------------

def _read(path):
    return open(path, errors="replace").read() if path and os.path.isfile(path) else ""


def leg(args, name):
    g = lambda k: getattr(args, f"{name}_{k}", None)       # noqa: E731
    text = _read(g("log"))
    mtext = _read(g("metrics")) or None
    ttext = _read(g("timing_log"))
    recs, bad = read_census(g("census"))
    return {"text": text, "timing_text": ttext, "recs": recs, "bad_lines": bad, "bench": read_bench(g("bench")),
            "accept": acceptance(text, args.framework, mtext, q=args.q),
            "accept_timing": acceptance(ttext, args.framework, q=args.q),
            "log": g("log"), "timing_log": g("timing_log"), "census": g("census")}


def _ex(rs):
    return [{k: r.get(k) for k in ("rank", "pid", "kind", "R", "T", "Q", "graph", "kernel_calls", "why", "count")}
            for r in rs[:EXAMPLES]]


def check(args):
    support = json.load(open(args.support))
    cases = support_cases(support)
    layers = support.get("layers")
    lpr = int(args.layers_per_rank or (len(layers) if isinstance(layers, list) else 1))
    concs = tuple(int(x) for x in str(args.concurrency).split(",") if x.strip())
    legs = {"on": leg(args, "on"), "off": leg(args, "off")}
    if args.aa_log or args.aa_bench:
        legs["aa"] = {"text": _read(args.aa_log), "bench": read_bench(args.aa_bench)}
        legs["aa"]["accept"] = acceptance(legs["aa"]["text"], args.framework, q=args.q)
    failures = []

    def fail(code, text, n=None, examples=None):
        failures.append({"code": code, "text": text, "count": n, "examples": examples or []})

    on, off = legs["on"], legs["off"]
    rep = {"schema": SCHEMA, "framework": args.framework, "q": args.q, "tp": args.tp, "cases": sorted(cases),
           "layers_per_rank": lpr, "legs": {}}
    frozen_phases = sorted({c[0] for c in cases})
    declared = [str(p) for p in support.get("phases") or []]
    if not cases or any(p not in frozen_phases for p in declared if p in TARGET_KINDS):
        fail("support_cases_missing", f"support.json gives no frozen (phase, T, Q) for phases {declared} "
                                      f"(cases {sorted(cases)}): which forwards must run the kernel is unknown")
    if not on["recs"]:
        fail("census_missing", f"the ON leg wrote no census record ({on['census']}): the hook did not run")
    eng = engagement(on["text"], world=args.tp)
    if eng["verdict"] != "engaged":
        fail("not_engaged", f"census ON log: [mk_guard] verdict {eng['verdict']} (ranks {eng['ranks']}, missing "
                            f"{eng['missing_ranks']}, reasons {eng['reasons'][:2]})")
    teng = engagement(on["timing_text"], world=args.tp)
    if teng["verdict"] != "engaged":
        fail("timing_not_engaged", f"timing ON log ({on['timing_log']}): [mk_guard] verdict {teng['verdict']} (ranks "
                                   f"{teng['ranks']}, missing {teng['missing_ranks']}): the ON timing numbers are not "
                                   "proven to be the kernel's")
    want_ranks = list(range(int(args.tp)))
    for name in ("on", "off"):
        L = legs[name]
        by, fails, use, per_rank = census(L["recs"], cases, lpr)
        rep["legs"][name] = {"census_rank": use, "by_kind": by, "records": _total(L["recs"]), "per_rank": {
                                 str(k): v for k, v in per_rank.items()},
                             "bad_census_lines": L["bad_lines"], "acceptance": L["accept"],
                             "acceptance_timing": L["accept_timing"], "bench": L["bench"],
                             "engagement": engagement(L["text"], world=args.tp),
                             "engagement_timing": engagement(L["timing_text"], world=args.tp),
                             "skipped": {str(list(k) if k else None): v for k, v in skipped(L["text"]).items()}}
        if L["recs"]:
            miss = [r for r in want_ranks if r not in per_rank]
            extra = [r for r in per_rank if r not in want_ranks]
            if miss or extra:
                fail("census_rank_missing", f"{name}: census records for ranks {sorted(per_rank, key=str)}, the TP "
                                            f"group is {want_ranks} (a rank without census is not known)")
            for r in want_ranks:
                pr = per_rank.get(r)
                if pr and (pr["serving_verify"] == 0 or pr["serving_draft"] == 0):
                    fail("spd_not_on", f"{name} rank {r}: {pr['serving_verify']} serving target_verify and "
                                       f"{pr['serving_draft']} serving draft forwards: speculative decoding did not "
                                       "run (captures do not count)")
                if name == "on" and pr:
                    # with SPD on the target runs (almost) only verify steps: the verify phase must have engaged; a
                    # frozen decode shape that did occur is checked by supported_native
                    never = [p for p in frozen_phases if p == "target_verify" and not pr["kernel_by_phase"].get(p)]
                    if never:
                        fail("phase_not_engaged", f"on rank {r}: no serving forward of a frozen {never} case ran the "
                                                  "kernel")
        if name == "on":
            if fails["supported_native"]:
                fail("supported_native", "target forwards of a frozen (phase, T, Q) ran native / partially (any rank)",
                     _total(fails["supported_native"]), _ex(fails["supported_native"]))
            if fails["census_unresolved"]:
                fail("census_unresolved", "forwards whose kernel path the census cannot tell (graph replay without "
                                          "a capture record, or kind unknown)", _total(fails["census_unresolved"]),
                     _ex(fails["census_unresolved"]))
        if fails["draft_engaged"]:
            fail("draft_engaged", f"{name}: draft forwards entered the kernel", _total(fails["draft_engaged"]),
                 _ex(fails["draft_engaged"]))
        if fails["unfrozen_kernel"]:
            fail("unfrozen_kernel", f"{name}: prefill / mixed / idle / unknown forwards entered the kernel",
                 _total(fails["unfrozen_kernel"]), _ex(fails["unfrozen_kernel"]))
        if name == "off":
            kc = [r for r in L["recs"] if isinstance(r.get("kernel_calls"), int) and r["kernel_calls"] > 0]
            if kc or engagement(L["text"])["n_lines"] or engagement(L["timing_text"])["n_lines"]:
                fail("off_contaminated", "the OFF legs ran the kernel / logged [mk_guard] lines", _total(kc), _ex(kc))
        if not L["accept"]:
            fail("acceptance_missing", f"{name}: no acceptance length in {L['log']}")
        miss = [c for c in concs if c not in L["bench"]]
        if miss:
            fail("bench_missing", f"{name}: no bench result at concurrency {miss}")
    # reported: acceptance and speed
    a_on, a_off = (legs["on"]["accept"] or {}).get("mean"), (legs["off"]["accept"] or {}).get("mean")
    acc = {"on": a_on, "off": a_off, "on_timing": (on["accept_timing"] or {}).get("mean"),
           "off_timing": (off["accept_timing"] or {}).get("mean")}
    if a_on and a_off:
        acc["rel_change"] = a_on / a_off - 1.0
        a_aa = (legs.get("aa", {}).get("accept") or {}).get("mean")
        if a_aa:
            acc["aa_rel_spread"] = abs(a_aa / a_off - 1.0)
            acc["within_aa_spread"] = abs(acc["rel_change"]) <= acc["aa_rel_spread"]
    rep["acceptance"] = acc
    speed = {}
    for c in concs:
        b1, b0 = on["bench"].get(c) or {}, off["bench"].get(c) or {}
        row = {"on": b1, "off": b0}
        for k in ("median_itl_ms", "median_tpot_ms"):
            if b1.get(k) and b0.get(k):
                row[f"{k}_ratio_on_off"] = float(b1[k]) / float(b0[k])
        for leg_name, b, a in (("on", b1, acc["on_timing"] or a_on), ("off", b0, acc["off_timing"] or a_off)):
            if b.get("median_tpot_ms") and a:
                row[f"step_ms_derived_{leg_name}"] = float(b["median_tpot_ms"]) * float(a)
        speed[c] = row
    rep["speed"] = speed
    rep["failures"] = failures
    rep["status"] = "FAIL" if failures else "PASS"
    return rep


def table(rep):
    lines = []
    for name in ("on", "off"):
        L = rep["legs"].get(name) or {}
        lines.append(f"[{name}] rank {L.get('census_rank')} records {L.get('records')} engagement "
                     f"{(L.get('engagement') or {}).get('verdict')} acceptance {(L.get('acceptance') or {}).get('mean')}")
        lines.append(f"  {'kind':14s} {'forwards':>8s} {'kernel':>7s} {'native':>7s} {'partial':>7s} {'unres':>6s}  why")
        for k in KINDS:
            b = (L.get("by_kind") or {}).get(k) or {}
            if not b.get("forwards"):
                continue
            why = "; ".join(f"{w} x{n}" for w, n in sorted(b["why"].items(), key=lambda x: -x[1])[:3])
            lines.append(f"  {k:14s} {b['forwards']:8d} {b['kernel']:7d} {b['native']:7d} {b['partial']:7d} "
                         f"{b['unresolved']:6d}  {why}")
    a = rep.get("acceptance") or {}
    lines.append(f"acceptance: on {a.get('on')} off {a.get('off')} rel_change {a.get('rel_change')} "
                 f"aa_spread {a.get('aa_rel_spread')}")
    for c, row in sorted((rep.get("speed") or {}).items()):
        lines.append(f"c={c}: ITL on {row['on'].get('median_itl_ms')} off {row['off'].get('median_itl_ms')} "
                     f"(ratio {row.get('median_itl_ms_ratio_on_off')}); TPOT on {row['on'].get('median_tpot_ms')} "
                     f"off {row['off'].get('median_tpot_ms')}; step~ on {row.get('step_ms_derived_on')} "
                     f"off {row.get('step_ms_derived_off')}")
    for f in rep.get("failures") or []:
        lines.append(f"FAIL {f['code']}: {f['text']}" + (f" (count {f['count']})" if f.get("count") else ""))
    codes = sorted({f["code"] for f in rep.get("failures") or []})
    lines.append(f"SPD_CENSUS: {rep['status']}" + (f" ({', '.join(codes)})" if codes else ""))
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["selftest"]:
        import spd_selftest
        return spd_selftest.main(argv[1:])
    ap = argparse.ArgumentParser(prog="spd_report.py")
    ap.add_argument("--framework", required=True, choices=sorted(ACCEPT_PATTERNS))
    ap.add_argument("--q", type=int, required=True)
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--support", required=True)
    ap.add_argument("--layers-per-rank", type=int, default=None)
    ap.add_argument("--concurrency", default=",".join(map(str, CONCURRENCY)))
    for name in ("on", "off"):
        for k in ("census", "log", "bench", "metrics", "timing-log"):
            ap.add_argument(f"--{name}-{k}", default=None)
    ap.add_argument("--aa-log", default=None)
    ap.add_argument("--aa-bench", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rep = check(a)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rep, fh, indent=1, default=str)
    print(table(rep))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.exit(main())
