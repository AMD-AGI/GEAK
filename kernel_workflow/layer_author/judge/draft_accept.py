#!/usr/bin/env python3
# new: MKDRAFT (DRAFTER_DESIGN.md section 8, rule P1 fixed by the user with m = 1.0%, USER_DECISIONS 2026-12-23 23:21)
"""Drafter acceptance-length judge: per-request records of the arms REF / REF2 / DRF -> PASS | FAIL | no_verdict.

Arms (same container, the drafter task's frozen TP group, deployment flags, CUDA graphs on, greedy, ignore_eos, every
request generates ``DRAFT_ACCEPT_MAX_NEW_TOKENS``): REF = target native + draft native; REF2 = REF after a server
restart (the A/A); DRF = target native + draft MONOKERNEL. Per request (SGLang ``meta_info``): ``completion_tokens``,
``spec_verify_ct`` (verify steps) and ``spec_correct_drafts_histogram`` (index = draft tokens accepted in one verify
step, bonus excluded; value = steps).

Per concurrency c in ``DRAFT_ACCEPT_CONCURRENCY`` (all must hold for PASS):
  A = sum(completion_tokens) / sum(verify steps) of an arm; D = 1 - A_DRF / A_REF (relative drop).
  p_k = #steps(accepted >= k) / #steps(accepted >= k - 1), k = 1..K (K = num_draft_tokens - 1).
  Paired bootstrap over prompts (``DRAFT_ACCEPT_BOOT_B`` replicates, seed ``DRAFT_ACCEPT_BOOT_SEED``; the same
  resampled prompt set for every arm and statistic).
  1. A/A power gate (REF2 vs REF, computed before DRF is looked at): both one-sided (1 - alpha) bounds of D_AA inside
     (-m * AA_FRACTION, m * AA_FRACTION). Else no_verdict: escalate N to ``DRAFT_ACCEPT_N_ESCALATE`` once; a gate that
     fails at the escalated N stops (report to the user). m is never widened.
  2. PASS needs UCB_(1-alpha)(D) < m AND for every k the UCB_(1-alpha/K)(p_k(REF) - p_k(DRF)) < POS_MARGIN_ABS.
     Anything else with a passing gate is FAIL. FAIL is never rerun; only no_verdict may be.
Preconditions (else no_verdict -- the drafter was not measured): a census for DRF on every TP rank with the
drafter engaged and kernel share of the frozen-shape draft steps >= ``DRAFT_ACCEPT_ENGAGED_MIN``; a census given for
REF / REF2 must show 0 kernel draft steps. Malformed input (wrong N, prompts differ between arms, histogram that does
not add up, wrong token count) is refused (``verdict: "refused"``), never judged.

No CLI option or input field changes a constant: they are read from CONSTANTS.json only.
CLI: ``draft_accept.py judge <records.json> [--out verdict.json]``; exit 0 PASS, 1 FAIL, 2 no_verdict, 3 refused.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, "CONSTANTS.json")))
SCHEMA = "mk.draft_accept/1"
ARMS = ("REF", "REF2", "DRF")
PASS, FAIL, NV, REFUSED = "PASS", "FAIL", "no_verdict", "refused"
EXIT = {PASS: 0, FAIL: 1, NV: 2, REFUSED: 3}
BOOT_CHUNK = 250


# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
class Refused(ValueError):
    """Input that cannot be judged (malformed or not the frozen protocol)."""


# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
def _consts():
    return {k: C[k] for k in sorted(C) if k.startswith("DRAFT_ACCEPT_")}


# ---------------------------------------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------------------------------------

# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
def _arm_arrays(recs, ids, K, arm, c):
    """Per-prompt arrays in ``ids`` order: tokens [N], verify steps [N], ge [K + 1, N] (#steps accepted >= k)."""
    import numpy as np
    by = {}
    for r in recs:
        pid = str(r.get("prompt_id"))
        if pid in by:
            raise Refused(f"{arm} c={c}: prompt {pid} twice")
        by[pid] = r
    if set(by) != set(ids):
        raise Refused(f"{arm} c={c}: prompts differ from REF's ({len(set(by) ^ set(ids))} not in both)")
    N = len(ids)
    tok = np.zeros(N, dtype=np.float64)
    ver = np.zeros(N, dtype=np.float64)
    ge = np.zeros((K + 1, N), dtype=np.float64)
    want = int(C["DRAFT_ACCEPT_MAX_NEW_TOKENS"])
    for i, pid in enumerate(ids):
        r = by[pid]
        try:
            t, v = int(r["completion_tokens"]), int(r["spec_verify_ct"])
            h = [int(x) for x in r["spec_correct_drafts_histogram"]]
        except (KeyError, TypeError, ValueError) as e:
            raise Refused(f"{arm} c={c} prompt {pid}: record without completion_tokens / spec_verify_ct / "
                          f"spec_correct_drafts_histogram ({type(e).__name__}: {e})")
        if t != want:
            raise Refused(f"{arm} c={c} prompt {pid}: {t} completion tokens, the protocol generates exactly {want} "
                          f"(greedy, ignore_eos)")
        if v < 1 or any(x < 0 for x in h) or sum(h) != v:
            raise Refused(f"{arm} c={c} prompt {pid}: histogram {h} does not add up to {v} verify steps")
        if len(h) > K + 1:
            if any(h[K + 1:]):
                raise Refused(f"{arm} c={c} prompt {pid}: a step accepted more than K = {K} draft tokens")
            h = h[:K + 1]
        h = h + [0] * (K + 1 - len(h))
        tok[i], ver[i] = t, v
        acc = 0
        for k in range(K, -1, -1):
            acc += h[k]
            ge[k, i] = acc
    return tok, ver, ge


# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
def _census_problem(arm, cen, tp, need_engaged, verify_steps=None, c=None):
    """None when the arm's census is acceptable, else why the drafter was not measured (no_verdict). Every arm needs
    a census BOUND to its own run (``bound``: taken as the census delta over that arm's requests,
    tools/draft_accept/accept_client.py ``run --census-dir``) on exactly the TP group's ranks; each rank's serving
    draft forwards of the run must cover the arm's verify steps (>= sum(spec_verify_ct) / c: a draft forward serves
    at most c in-flight requests). DRF: engaged, kernel share >= ENGAGED_MIN; REF / REF2: no kernel draft step."""
    if cen is None:
        return f"{arm}: no census (the arm's draft steps were not recorded)"
    if not isinstance(cen, dict) or cen.get("bound") is not True:
        return f"{arm}: the census is not bound to this run (take it with accept_client run --census-dir)"
    ranks = cen.get("ranks")
    if not isinstance(ranks, dict) or sorted(map(str, ranks)) != [str(r) for r in range(tp)]:
        return f"{arm}: census ranks {sorted(ranks or {})} are not the TP group's {list(range(tp))}"
    for r in range(tp):
        x = ranks.get(str(r)) or {}
        try:
            n, k = int(x.get("draft_steps", 0)), int(x.get("kernel_steps", 0))
            fw = int(x.get("run_draft_forwards", 0))
        except (TypeError, ValueError):
            return f"{arm}: census of rank {r} unreadable"
        if k > n or k < 0:
            return f"{arm}: census of rank {r} has {k} kernel steps of {n} draft steps"
        if verify_steps is not None and c and fw * int(c) < int(verify_steps):
            return (f"{arm}: rank {r} recorded {fw} draft forwards during the run, fewer than its "
                    f"{verify_steps} verify steps / c {c}: the census does not cover this run")
        if need_engaged:
            if not x.get("engaged"):
                return f"{arm}: rank {r} has no drafter engaged line"
            if n < 1 or k / n < float(C["DRAFT_ACCEPT_ENGAGED_MIN"]):
                return (f"{arm}: rank {r} ran {k} of {n} frozen-shape draft steps on the kernel "
                        f"(< {C['DRAFT_ACCEPT_ENGAGED_MIN']})")
        elif k:
            return f"{arm}: rank {r} ran {k} draft steps on the kernel (this arm must be native)"
    return None


# ---------------------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------------------

# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
def _boot(arrs, K, B, seed):
    """Paired percentile bootstrap: per replicate the same resampled prompts for every arm. Returns
    {"D_AA": [B], "D": [B], "drop": [K, B]} (``drop[k-1]`` = p_k(REF) - p_k(DRF); an undefined p_k = +inf drop)."""
    import numpy as np
    N = arrs["REF"][0].shape[0]
    rng = np.random.default_rng(seed)
    out = {"D_AA": np.empty(B), "D": np.empty(B), "drop": np.empty((K, B))}
    done = 0
    while done < B:
        b = min(BOOT_CHUNK, B - done)
        idx = rng.integers(0, N, size=(b, N))
        st = {}
        for a in ARMS:
            tok, ver, ge = arrs[a]
            A = tok[idx].sum(1) / ver[idx].sum(1)
            g = ge[:, idx].sum(2)                      # [K + 1, b]
            with np.errstate(divide="ignore", invalid="ignore"):
                p = np.where(g[:-1] > 0, g[1:] / np.where(g[:-1] > 0, g[:-1], 1), np.nan)
            st[a] = (A, p)
        out["D_AA"][done:done + b] = 1.0 - st["REF2"][0] / st["REF"][0]
        out["D"][done:done + b] = 1.0 - st["DRF"][0] / st["REF"][0]
        drop = st["REF"][1] - st["DRF"][1]
        out["drop"][:, done:done + b] = np.where(np.isnan(drop), np.inf, drop)
        done += b
    return out


# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
def _point(arrs, K):
    import numpy as np
    pt = {}
    for a in ARMS:
        tok, ver, ge = arrs[a]
        g = ge.sum(1)
        pt[a] = {"A": float(tok.sum() / ver.sum()),
                 "p": [float(g[k] / g[k - 1]) if g[k - 1] > 0 else None for k in range(1, K + 1)],
                 "steps_ge": [int(x) for x in g]}
    return pt


# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
def _q(x, level):
    import numpy as np
    return float(np.quantile(x, level, method="linear"))


# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
def judge_c(c, block, K, tp, prior=None):
    """Verdict of one concurrency: {"verdict", "problems", "aa", "drf", "positions", ...}."""
    alpha = float(C["DRAFT_ACCEPT_ALPHA"])
    m = float(C["DRAFT_ACCEPT_MARGIN_REL"])
    aa_m = m * float(C["DRAFT_ACCEPT_AA_FRACTION"])
    pos_m = float(C["DRAFT_ACCEPT_POS_MARGIN_ABS"])
    res = {"c": c, "verdict": None, "problems": []}
    arms = block.get("arms") or {}
    if set(arms) != set(ARMS):
        raise Refused(f"c={c}: arms {sorted(arms)} (need exactly {list(ARMS)})")
    ids = [str(r.get("prompt_id")) for r in arms["REF"].get("requests") or []]
    N = len(ids)
    if N not in (int(C["DRAFT_ACCEPT_N"]), int(C["DRAFT_ACCEPT_N_ESCALATE"])):
        raise Refused(f"c={c}: {N} prompts (the protocol runs DRAFT_ACCEPT_N = {C['DRAFT_ACCEPT_N']}, or once "
                      f"DRAFT_ACCEPT_N_ESCALATE = {C['DRAFT_ACCEPT_N_ESCALATE']})")
    shas = {a: arms[a].get("prompts_sha256") for a in ARMS}
    pin = C.get("DRAFT_ACCEPT_PROMPTS_SHA256")
    if not pin:
        raise Refused("DRAFT_ACCEPT_PROMPTS_SHA256 is not pinned: pin the prompt file's sha256 in CONSTANTS before the "
                      "first run (DRAFTER_DESIGN 8.1)")
    if set(shas.values()) != {pin}:
        raise Refused(f"c={c}: prompt file sha256 {shas} is not the pinned {pin}")
    if N == int(C["DRAFT_ACCEPT_N_ESCALATE"]):
        pc = ((prior or {}).get("per_c") or {}).get(str(c)) or {}
        if not (isinstance(prior, dict) and prior.get("schema") == SCHEMA + ".verdict" and prior.get("verdict") == NV
                and pc.get("N") == int(C["DRAFT_ACCEPT_N"]) and (pc.get("aa") or {}).get("ok") is False
                and pc.get("prompts_sha256") == pin):
            raise Refused(f"c={c}: N = {N} only as the one escalation after a no_verdict A/A gate at N = "
                          f"{C['DRAFT_ACCEPT_N']} (records 'escalation_of': that verdict, same pinned prompts)")
    arrs = {a: _arm_arrays(arms[a].get("requests") or [], ids, K, a, c) for a in ARMS}
    res["N"] = N
    res["prompts_sha256"] = pin
    res["escalated"] = N == int(C["DRAFT_ACCEPT_N_ESCALATE"])
    for a in ARMS:
        why = _census_problem(a, arms[a].get("census"), tp, need_engaged=(a == "DRF"),
                              verify_steps=int(arrs[a][1].sum()), c=c)
        if why:
            res["problems"].append(why)
    res["point"] = _point(arrs, K)
    if res["problems"]:
        res["verdict"] = NV
        return res
    bs = _boot(arrs, K, int(C["DRAFT_ACCEPT_BOOT_B"]), int(C["DRAFT_ACCEPT_BOOT_SEED"]))
    aa_lo, aa_hi = _q(bs["D_AA"], alpha), _q(bs["D_AA"], 1 - alpha)
    res["aa"] = {"D_hat": 1 - res["point"]["REF2"]["A"] / res["point"]["REF"]["A"], "lcb": aa_lo, "ucb": aa_hi,
                 "bound": aa_m, "ok": -aa_m < aa_lo and aa_hi < aa_m}
    if not res["aa"]["ok"]:
        res["verdict"] = NV
        res["problems"].append(
            f"A/A power gate: D_AA bounds [{aa_lo:.5f}, {aa_hi:.5f}] not inside (-{aa_m}, {aa_m}): " +
            ("stop and report to the user (already at the escalated N; m is never widened)" if res["escalated"]
             else f"rerun every arm once with N = {C['DRAFT_ACCEPT_N_ESCALATE']}"))
        return res
    ucb = _q(bs["D"], 1 - alpha)
    res["drf"] = {"D_hat": 1 - res["point"]["DRF"]["A"] / res["point"]["REF"]["A"], "ucb": ucb, "margin": m,
                  "ok": ucb < m}
    lvl = 1 - alpha / K
    res["positions"] = []
    for k in range(1, K + 1):
        u = _q(bs["drop"][k - 1], lvl)
        pr, pd = res["point"]["REF"]["p"][k - 1], res["point"]["DRF"]["p"][k - 1]
        res["positions"].append({"k": k, "drop_hat": None if pr is None or pd is None else pr - pd,
                                 "ucb": u if math.isfinite(u) else None, "margin": pos_m,
                                 "ok": math.isfinite(u) and u < pos_m})
    if not res["drf"]["ok"]:
        res["problems"].append(f"relative drop D: one-sided {1 - alpha:.0%} upper bound {ucb:.5f} >= m = {m}")
    for p in res["positions"]:
        if not p["ok"]:
            res["problems"].append(f"chain position k={p['k']}: drop of p_k upper bound "
                                   f"{p['ucb'] if p['ucb'] is not None else 'undefined'} >= {pos_m} (Bonferroni "
                                   f"alpha/{K})")
    res["verdict"] = PASS if not res["problems"] else FAIL
    return res


# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
def judge(spec):
    """The verdict of a records file (dict). Never raises for malformed input: verdict ``refused``."""
    out = {"schema": SCHEMA + ".verdict", "verdict": None, "problems": [], "per_c": {}, "constants": _consts()}
    try:
        if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
            raise Refused(f"schema {spec.get('schema') if isinstance(spec, dict) else type(spec).__name__} "
                          f"(need {SCHEMA})")
        try:
            q = int(spec["num_draft_tokens"])
            tp = int(spec["tp"])
        except (KeyError, TypeError, ValueError):
            raise Refused("num_draft_tokens and tp are required integers")
        if q < 2 or tp < 1:
            raise Refused(f"num_draft_tokens {q} (>= 2), tp {tp} (>= 1)")
        sup = spec.get("support")
        stp = (sup or {}).get("tp") if isinstance(sup, dict) else None
        stp = [stp] if isinstance(stp, int) else stp
        dq = {int(x.get("q_per_req", 0)) for x in ((sup or {}).get("cases") or []) if isinstance(x, dict)
              and x.get("phase") == "draft_extend"} if isinstance(sup, dict) else set()
        if not isinstance(stp, list) or tp not in stp or dq != {q}:
            raise Refused(f"tp {tp} / num_draft_tokens {q} not those of the drafter hand-back's support.json "
                          f"(records 'support': tp {stp}, draft_extend Q {sorted(dq)})")
        K = q - 1
        runs = spec.get("concurrency") or {}
        if not isinstance(runs, dict):
            raise Refused("concurrency: {c: {arms: {...}}}")
        extra = sorted(set(map(str, runs)) - {str(c) for c in C["DRAFT_ACCEPT_CONCURRENCY"]})
        if extra:
            raise Refused(f"concurrency {extra} is not part of the protocol {C['DRAFT_ACCEPT_CONCURRENCY']}")
        for c in C["DRAFT_ACCEPT_CONCURRENCY"]:
            block = runs.get(str(c))
            if block is None:
                out["per_c"][str(c)] = {"c": c, "verdict": NV, "problems": [f"c={c}: not run"]}
                continue
            out["per_c"][str(c)] = judge_c(c, block, K, tp, spec.get("escalation_of"))
    except Refused as e:
        out["verdict"] = REFUSED
        out["problems"] = [str(e)]
        out["per_c"] = {}
        return out
    vs = [r["verdict"] for r in out["per_c"].values()]
    out["verdict"] = FAIL if FAIL in vs else (PASS if vs and all(v == PASS for v in vs) else NV)
    out["problems"] = [f"c={k}: {p}" for k, r in out["per_c"].items() for p in r["problems"]]
    return out


# new: MKDRAFT2 (DRAFTER_DESIGN 8.2)
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge")
    j.add_argument("records")
    j.add_argument("--out")
    a = ap.parse_args(argv)
    with open(a.records) as fh:
        spec = json.load(fh)
    res = judge(spec)
    txt = json.dumps(res, indent=1, sort_keys=True)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    print(json.dumps({"verdict": res["verdict"], "problems": res["problems"]}, indent=1))
    return EXIT[res["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
