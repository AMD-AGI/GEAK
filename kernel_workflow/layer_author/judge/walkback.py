"""Optimize acceptance (judge_specs §8): the lane's kernel_src candidates, newest first, each judged by the optimize
gate (``direct_gate.check(phase="optimize")``) on a workspace built from the ORIGINAL frozen task snapshot plus the
Contract's ``meta_patch``; the first that passes wins. Reaching the seed (``verdict/direct.json.kernel_src_sha``,
S-20) stops the walk; a no_verdict stops it with no winner. No speed criterion (speedup is reported only).

``export_candidates`` (called by ``cold_verify lock optimize``) exports the candidates from the lane workspace into
the lock snapshot: the working tree, then ``git rev-list --max-count=max_n HEAD`` (OLD fuse_gate.walkback:3826-3846).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess

C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CONSTANTS.json")))
OPTIMIZE_WALKBACK_MAX = int(C["OPTIMIZE_WALKBACK_MAX"])
CANDIDATES_FILE = "candidates.json"


# new: M2-W1 (the candidate list of OLD fuse_gate.walkback:3826-3846, exported at lock time into the snapshot)
def export_candidates(lane_ws, dest, max_n=OPTIMIZE_WALKBACK_MAX):
    """``[{"label", "commit", "kernel_src", "problems"}]``: ``worktree`` (the lane's kernel_src as it is now) then
    the lane's last ``max_n`` commits (``git archive <commit> kernel_src``), each under ``dest/<i>/kernel_src``.
    A commit whose archive fails (or that has no kernel_src) is listed with ``kernel_src`` None and its problem, as
    OLD recorded it among the tried. Writes ``dest/candidates.json``."""
    lane_ws, dest = os.path.abspath(lane_ws), os.path.abspath(dest)
    os.makedirs(dest, exist_ok=True)
    cands = [("worktree", None)]
    r = subprocess.run(["git", "-C", lane_ws, "rev-list", f"--max-count={int(max_n)}", "HEAD"],
                       capture_output=True, text=True)
    cands += [(c[:12], c) for c in r.stdout.split()] if r.returncode == 0 else []
    out = []
    for i, (label, commit) in enumerate(cands):
        root = os.path.join(dest, str(i))
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root)
        rec = {"label": label, "commit": commit, "kernel_src": None, "problems": []}
        if commit:
            arch = subprocess.run(["git", "-C", lane_ws, "archive", commit, "kernel_src"], capture_output=True)
            if arch.returncode != 0:
                rec["problems"].append(f"git archive failed: {arch.stderr.decode(errors='replace')[-300:]}")
                out.append(rec)
                continue
            subprocess.run(["tar", "-x", "-C", root], input=arch.stdout, check=True)
        else:
            src = os.path.join(lane_ws, "kernel_src")
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(root, "kernel_src"), symlinks=True,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        ks = os.path.join(root, "kernel_src")
        if os.path.isdir(ks):
            rec["kernel_src"] = ks
        else:
            rec["problems"].append(f"no kernel_src in {label}")
        out.append(rec)
    with open(os.path.join(dest, CANDIDATES_FILE), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


# new: M2-W1 (lazy: the CPU tests inject a fake gate)
def _gate():
    import direct_gate
    return direct_gate


# new: M2-W1 (NoVerdict by class name, INTERFACE §2)
def _is_no_verdict(exc):
    return type(exc).__name__ == "NoVerdict"


# from: kernel_workflow/layer/scripts/fuse_gate.py:walkback:3805 @044c6464 cut: lane seal (t0fix_profile.lane_seal, :3816-3824, profile machinery); candidates exported at lock (export_candidates) instead of read from the live lane; seed = verdict/direct.json kernel_src_sha (S-20) instead of the task's installed kernel_src; candidate ws built from the frozen task snapshot + meta_patch (O-5); install_winner cut (nothing is installed into the task: cold_verify installs the winner under W/optimize/installed); NoVerdict exception = no_verdict; status field (accepted | unchanged | rejected | no_verdict, judge_specs §8)
def walkback(task, candidates, work, *, seed_sha, meta_patch, contract, gpu_ids, max_n=OPTIMIZE_WALKBACK_MAX,
             gate=None):
    task, work = os.path.abspath(task), os.path.abspath(work)
    os.makedirs(work, exist_ok=True)
    G = gate or _gate()
    if not seed_sha:
        return {"ok": False, "status": "rejected", "winner": None, "walked_back": None, "reached_seed": False,
                "tried": [], "no_verdict": False, "warnings": [],
                "problems": ["walkback: no seed sha (verdict/direct.json kernel_src_sha) -- the direct verdict is missing"]}
    seen, tried, winner, reached_seed, no_verdict = set(), [], None, False, False
    for i, c in enumerate(candidates):
        if len(tried) >= max_n:
            break
        label, commit, src = c.get("label"), c.get("commit"), c.get("kernel_src")
        if c.get("problems") or not src or not os.path.isdir(src):
            tried.append({"label": label, "commit": commit, "ok": False,
                          "problems": list(c.get("problems") or []) or [f"no kernel_src in {label}"]})
            continue
        sha = G.tree_sha(src)
        if sha == seed_sha:
            reached_seed = True
            break
        if sha in seen:
            continue
        seen.add(sha)
        ws = G.candidate_ws(task, src, os.path.join(work, f"wb{i}", "workspace"), meta_patch)
        row = {"label": label, "commit": commit, "kernel_src": src, "kernel_src_sha": sha, "workspace": ws}
        try:
            g = G.check(task, ws, phase="optimize", contract=contract, meta_patch=meta_patch,
                        work=os.path.join(work, f"wb{i}", "gate"), gpu_ids=gpu_ids)
        except Exception as exc:  # noqa: BLE001 -- only NoVerdict is an environment fault; anything else re-raised
            if not _is_no_verdict(exc):
                raise
            tried.append(dict(row, ok=False, no_verdict=True, problems=[f"no_verdict: {exc}"]))
            no_verdict = True
            break
        row.update(ok=bool(g.get("ok")), speedup=g.get("speedup"), problems=list(g.get("problems") or []),
                   warnings=list(g.get("warnings") or []), launches_per_layer=g.get("launches_per_layer"))
        tried.append(row)
        if g.get("ok"):
            winner = row
            break
        if g.get("no_verdict"):
            # A newer state that was never measured must not lose to an older one: stop, accept nothing.
            row["no_verdict"] = True
            no_verdict = True
            break
    if winner:
        status = "accepted"
    elif no_verdict:
        status = "no_verdict"
    elif reached_seed or not tried:
        status = "unchanged"
    else:
        status = "rejected"
    problems = []
    if status == "rejected":
        problems.append(f"walkback: none of the {len(tried)} lane candidate(s) passed the optimize gate and the walk "
                        f"did not reach the seed (the direct seed stays the deliverable)")
    elif status == "no_verdict":
        problems.append("no_verdict: walkback stopped at a candidate without a verdict (rerun the same lock)")
    res = {"ok": status in ("accepted", "unchanged"), "status": status,
           "winner": ({k: winner.get(k) for k in ("label", "commit", "kernel_src", "kernel_src_sha", "speedup", "launches_per_layer",
                                                   "workspace")} if winner else None),
           "walked_back": (len(tried) - 1) if winner else None, "reached_seed": reached_seed, "tried": tried,
           "seed_sha": seed_sha, "no_verdict": no_verdict, "problems": problems, "warnings": []}
    with open(os.path.join(work, "walkback.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    return res
