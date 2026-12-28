#!/usr/bin/env python3
# new: MKDRAFT2 (method tool, unpinned; the verdict is judge/draft_accept.py)
"""Collect the per-request acceptance records of one arm of the drafter acceptance protocol, and assemble the
records file ``judge/draft_accept.py judge`` reads.

  run      --url http://127.0.0.1:PORT --prompts P.jsonl --concurrency C --out ARM.json [--n N] --census-dir D
           POST /generate (SGLang native API) for the first N prompts of P.jsonl (one JSON object per line with
           "id" and "text"; the text already carries the chat template), greedy (temperature 0), ignore_eos, exactly
           DRAFT_ACCEPT_MAX_NEW_TOKENS new tokens (read from the judge's CONSTANTS.json, no option changes it),
           C requests in flight. Keeps meta_info.completion_tokens / spec_verify_ct / spec_correct_drafts_histogram
           per request. Any request without them -> exit 1 (the server is not running speculative decoding, or the
           version does not expose them: never guessed). N defaults to DRAFT_ACCEPT_N. --census-dir: the server's
           MK_CENSUS_OUT (census_hook installed in EVERY arm); the arm file keeps the census DELTA over its own
           requests (snapshot after a settle request before and after the run): the census is bound to the run.
  assemble --num-draft-tokens Q --tp TP --support SUPPORT.json --arm NAME:C=ARM.json .. --census NAME:C=CENSUS.json ..
           [--escalation-of VERDICT.json] --out RECORDS.json
           NAME in REF / REF2 / DRF; every arm needs its census (draft_census.py --arm ARM.json). --escalation-of: the
           N = 800 no_verdict whose A/A gate asked for the one escalation to 3200.

The prompt file's sha256 is recorded per arm; the judge refuses arms whose sha256 differ.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE = os.path.normpath(os.path.join(HERE, "..", "..", "judge"))
C = json.load(open(os.path.join(JUDGE, "CONSTANTS.json")))
KEEP = ("completion_tokens", "spec_verify_ct", "spec_correct_drafts_histogram")


def _prompts(path, n):
    raw = open(path, "rb").read()
    rows = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    if len(rows) < n:
        raise SystemExit(f"{path}: {len(rows)} prompts, {n} needed")
    ids = [str(r["id"]) for r in rows[:n]]
    if len(set(ids)) != n:
        raise SystemExit(f"{path}: duplicate prompt ids in the first {n}")
    return hashlib.sha256(raw).hexdigest(), rows[:n]


def _one(url, row, timeout):
    body = {"text": row["text"], "sampling_params": {"temperature": 0, "max_new_tokens": int(C["DRAFT_ACCEPT_MAX_NEW_TOKENS"]),
                                                      "ignore_eos": True}}
    req = urllib.request.Request(url.rstrip("/") + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    mi = out.get("meta_info") or {}
    rec = {"prompt_id": str(row["id"])}
    for k in KEEP:
        if k not in mi:
            raise RuntimeError(f"prompt {row['id']}: meta_info has no {k} (keys {sorted(mi)})")
        rec[k] = mi[k]
    return rec


SETTLE_S = 3.0       # > census_hook.FLUSH_S: the next forward flushes every rank's census snapshot


def _spd():
    p = os.path.join(HERE, "..", "spd_census", "spd_report.py")
    s = importlib.util.spec_from_file_location("_mk_spd_report_ac", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _census_counts(d):
    recs, _ = _spd().read_census(d)
    out = {}
    for r in recs:
        k = json.dumps({x: r.get(x) for x in r if x != "count"}, sort_keys=True)
        out[k] = out.get(k, 0) + int(r.get("count") or 1)
    return out


def _settle(url, timeout):
    """Wait past the census flush period, then one short request: its forwards flush every rank's snapshot."""
    time.sleep(SETTLE_S)
    body = {"text": "settle", "sampling_params": {"temperature": 0, "max_new_tokens": 2, "ignore_eos": True}}
    req = urllib.request.Request(url.rstrip("/") + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        r.read()


def census_delta(before, after):
    """Records whose count grew between two snapshots (``count`` = the growth): the run's own forwards."""
    out = []
    for k, n in sorted(after.items()):
        d = n - before.get(k, 0)
        if d > 0:
            out.append(dict(json.loads(k), count=d))
    return out


def run(a):
    n = int(a.n or C["DRAFT_ACCEPT_N"])
    if n not in (int(C["DRAFT_ACCEPT_N"]), int(C["DRAFT_ACCEPT_N_ESCALATE"])) and not a.smoke:
        raise SystemExit(f"--n {n}: the protocol runs {C['DRAFT_ACCEPT_N']} or {C['DRAFT_ACCEPT_N_ESCALATE']} "
                         f"(--smoke for a short non-verdict check)")
    sha, rows = _prompts(a.prompts, n)
    before = None
    if a.census_dir:
        _settle(a.url, a.timeout)
        before = _census_counts(a.census_dir)
    with ThreadPoolExecutor(max_workers=int(a.concurrency)) as ex:
        recs = list(ex.map(lambda r: _one(a.url, r, a.timeout), rows))
    out = {"prompts_sha256": sha, "prompts_file": os.path.abspath(a.prompts), "concurrency": int(a.concurrency),
           "n": n, "smoke": bool(a.smoke), "requests": recs}
    if a.census_dir:
        _settle(a.url, a.timeout)
        out["census_delta"] = census_delta(before, _census_counts(a.census_dir))
        out["census_dir"] = os.path.abspath(a.census_dir)
    with open(a.out, "w") as fh:
        json.dump(out, fh)
    print(json.dumps({"out": a.out, "n": n, "accept_length": sum(r["completion_tokens"] for r in recs) /
                      max(1, sum(r["spec_verify_ct"] for r in recs))}))
    return 0


def _pairs(items, what):
    out = {}
    for it in items or []:
        try:
            name, rest = it.split(":", 1)
            c, path = rest.split("=", 1)
        except ValueError:
            raise SystemExit(f"--{what} {it!r}: NAME:C=FILE")
        if name not in ("REF", "REF2", "DRF"):
            raise SystemExit(f"--{what} {it!r}: NAME in REF / REF2 / DRF")
        out[(name, str(int(c)))] = path
    return out


def assemble(a):
    arms, cens = _pairs(a.arm, "arm"), _pairs(a.census, "census")
    missing = sorted(set(arms) - set(cens))
    if missing:
        raise SystemExit(f"arms without a census: {missing} (every arm: draft_census.py --arm ARM.json)")
    conc = {}
    for (name, c), path in sorted(arms.items()):
        d = json.load(open(path))
        if d.get("smoke"):
            raise SystemExit(f"{path}: a --smoke arm is never judged")
        if str(d.get("concurrency")) != c:
            raise SystemExit(f"{path}: ran at concurrency {d.get('concurrency')}, named {c}")
        arm = {"prompts_sha256": d["prompts_sha256"], "requests": d["requests"]}
        if (name, c) in cens:
            arm["census"] = json.load(open(cens[(name, c)]))
        conc.setdefault(c, {"arms": {}})["arms"][name] = arm
    extra = set(cens) - set(arms)
    if extra:
        raise SystemExit(f"census without an arm: {sorted(extra)}")
    sup = json.load(open(a.support))
    spec = {"schema": "mk.draft_accept/1", "num_draft_tokens": int(a.num_draft_tokens), "tp": int(a.tp),
            "support": {"tp": sup.get("tp"), "cases": sup.get("cases")}, "concurrency": conc}
    if a.escalation_of:
        spec["escalation_of"] = json.load(open(a.escalation_of))
    with open(a.out, "w") as fh:
        json.dump(spec, fh)
    print(a.out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--prompts", required=True)
    r.add_argument("--concurrency", required=True, type=int)
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int)
    r.add_argument("--timeout", type=float, default=1800.0)
    r.add_argument("--smoke", action="store_true", help="any N, output marked smoke (never assembled)")
    r.add_argument("--census-dir", help="the server's MK_CENSUS_OUT: keep the census delta of this run")
    s = sub.add_parser("assemble")
    s.add_argument("--num-draft-tokens", required=True, type=int)
    s.add_argument("--tp", required=True, type=int)
    s.add_argument("--arm", action="append")
    s.add_argument("--census", action="append")
    s.add_argument("--support", required=True, help="the drafter hand-back's support.json")
    s.add_argument("--escalation-of", help="the N = 800 no_verdict verdict (only for the N = 3200 escalation)")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else assemble(a)


if __name__ == "__main__":
    sys.exit(main())
