#!/usr/bin/env python3
"""Assemble or check a fusion region hand-back (kernel_src/, support.json, init.py, ut_result.json, notes.md).

    fusion_handback.py assemble --task-dir T (--out D | --out-root R) [--final-patch P --lane-result JSON --region JSON
                                --check --gpu SPEC --timeout S]
    fusion_handback.py check --task-dir T --handback D [--run --gpu SPEC --timeout S]

Every hand-back is bound to its candidate: candidate_digest is the sha256 of its kernel_src/ (without _handback/).
--out-root R assembles into R/<digest[:16]>, so two candidates never share a directory, and an assembly always starts
from an empty directory (nothing of an earlier candidate survives). ut_result.json counts as correctness evidence only
when its candidate_digest equals the hand-back's; anything else (missing, another candidate's, a provisional lane
result) is re-verified by re-running the task's unittest on --gpu, and fails the check when no GPU is given.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HB_DIR = "_handback"
HB_FILES = ("support.json", "notes.md", "init.py", "ut_result.json")
FAILED = {"error", "fail", "failed", "rejected", "unknown", "incomplete", ""}
SPEEDUP_RE = re.compile(r"^(GEAK_WEIGHTED_SPEEDUP|GEAK_GEOMEAN_SPEEDUP)[=:]\s*([0-9.]+)", re.M)
MEM_RE = re.compile(r"^GEAK_EXTRA_MEM_MB[=:]\s*([0-9.]+)", re.M)


def _mem_budget(meta):
    b = ((meta or {}).get("acceptance") or {}).get("max_extra_mem_mb")
    return float(b) if isinstance(b, (int, float)) and b > 0 else None


def _extra_mem(ut):
    return next((float(v) for v in ((ut or {}).get(k) for k in ("extra_mem_mb", "memory_extra_mb"))
                 if isinstance(v, (int, float))), None)


def _load(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _dump(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")


def _speedup(ut):
    keys = ("final_weighted", "weighted_speedup", "final_speedup", "speedup", "final_geomean")
    return next((float(v) for v in ((ut or {}).get(k) for k in keys) if isinstance(v, (int, float)) and v > 0), 0.0)


def _ranks(d):
    try:
        n = int((d or {}).get("required_gpu_count") or 0)
    except (TypeError, ValueError):
        n = 0
    return n if n > 0 else (2 if (d or {}).get("mega") else 1)


_DIGEST_SKIP = {HB_DIR, "__pycache__", ".torch_ext"}


def candidate_digest(kernel_src):
    """sha256 over kernel_src/'s files (relative path + content), _handback/ and build caches excluded."""
    h = hashlib.sha256()
    for root, dirs, files in os.walk(kernel_src):
        dirs[:] = sorted(d for d in dirs if d not in _DIGEST_SKIP)
        for f in sorted(files):
            full = os.path.join(root, f)
            rel = os.path.relpath(full, kernel_src).replace(os.sep, "/")
            h.update(rel.encode() + b"\0")
            if os.path.islink(full):
                h.update(b"L" + os.readlink(full).encode())
            else:
                with open(full, "rb") as fh:
                    h.update(b"F" + fh.read())
            h.update(b"\0")
    return h.hexdigest()


def _lane_passed(lane):
    st = str((lane or {}).get("validation_status") or "").lower()
    return st not in FAILED and st != "flagged" and not (lane or {}).get("provisional")


def assemble(task_dir, final_patch, lane_result, out, region=None, out_root=None):
    problems, warnings = [], []
    src = os.path.join(task_dir, "kernel_src")
    if not os.path.isdir(src):
        return {"ok": False, "problems": [f"task dir has no kernel_src/: {task_dir}"], "warnings": [],
                "handback": out or out_root or ""}
    base = out_root or os.path.dirname(os.path.abspath(out))
    os.makedirs(base, exist_ok=True)
    work = tempfile.mkdtemp(prefix="hb_", dir=base)
    try:
        shutil.copytree(src, os.path.join(work, "kernel_src"), symlinks=True)
        if final_patch:
            p = subprocess.run(["git", "apply", "-p1", "--include=kernel_src/*", os.path.abspath(final_patch)],
                               cwd=work, capture_output=True, text=True)
            if p.returncode != 0:
                problems.append(f"final_patch does not apply to the task's kernel_src/: {p.stderr.strip()[:400]}")
        else:
            warnings.append("no final_patch: the hand-back is the task's kernel_src/ as it is")
        digest = candidate_digest(os.path.join(work, "kernel_src"))
        if out_root:
            out = os.path.join(out_root, digest[:16])
        # A fresh directory per assembly: no file of an earlier candidate (or an earlier try) survives.
        if os.path.lexists(out):
            shutil.rmtree(out) if os.path.isdir(out) and not os.path.islink(out) else os.remove(out)
        os.makedirs(out)
        dst = os.path.join(out, "kernel_src")
        shutil.copytree(os.path.join(work, "kernel_src"), dst, symlinks=True)
        hb = os.path.join(dst, HB_DIR)
        if os.path.isdir(hb):
            for name in os.listdir(hb):
                shutil.move(os.path.join(hb, name), os.path.join(out, name))
            shutil.rmtree(hb)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    lane = lane_result or {}
    # An implementer's ut_result.json is evidence for THIS candidate only when it names this candidate's digest.
    utp = os.path.join(out, "ut_result.json")
    ut_own = _load(utp)
    if os.path.exists(utp) and not (isinstance(ut_own, dict) and ut_own.get("candidate_digest") == digest):
        os.replace(utp, os.path.join(out, "ut_result.unbound.json"))
        warnings.append("the implementer's ut_result.json does not name this candidate's digest: kept as "
                        "ut_result.unbound.json, not used as evidence")
    if region is not None and not os.path.exists(os.path.join(out, "support.json")):
        _dump(os.path.join(out, "support.json"), {
            "phases": list(region.get("phases") or []) or ["the region UT's cases"],
            "m_range": region.get("m_range") or "the region UT's cases", "dtypes": [], "refusals": [], "derived": True,
            **({"required_gpu_count": region["required_gpu_count"]} if region.get("required_gpu_count") else {})})
        warnings.append("support.json was not written by the implementer: derived from the region (phases, m_range)")
    if not os.path.exists(utp):
        # The lane validated exactly final_patch, the patch applied here: its result is bound to this digest, unless
        # the lane itself did not pass it (flagged, failed) or offered it provisionally (no finalist re-test).
        bound = bool(final_patch) and _lane_passed(lane)
        _dump(utp, {
            "source": "kernel_lane", "note": "the lane's director re-ran the region UT on a fresh copy of the task dir",
            "validation_status": lane.get("validation_status", ""), "timing_basis": lane.get("timing_basis", ""),
            "final_speedup": lane.get("final_speedup"), "final_weighted": lane.get("final_weighted"),
            "final_geomean": lane.get("final_geomean"), "report_path": lane.get("report_path", ""),
            **({"provisional": lane["provisional"]} if lane.get("provisional") else {}),
            **({"candidate_digest": digest} if bound else {})})
    if not os.path.exists(os.path.join(out, "notes.md")):
        text = ""
        rp = lane.get("report_path") or ""
        if rp and os.path.isfile(rp):
            with open(rp, errors="replace") as fh:
                text = fh.read()
        with open(os.path.join(out, "notes.md"), "w") as fh:
            fh.write(text or f"# Hand-back\n\nAssembled from a kernel lane result: {json.dumps(lane)[:2000]}\n")
        warnings.append("notes.md was not written by the implementer: taken from the lane report")
    return {"ok": not problems, "problems": problems, "warnings": warnings, "handback": out, "candidate_digest": digest}


def _run_unittest(task_dir, handback, gpu, timeout):
    tmp = tempfile.mkdtemp(prefix="hb_run_")
    try:
        for name in os.listdir(task_dir):
            if name in ("kernel_src", "_cand_overlay"):
                continue
            os.symlink(os.path.join(os.path.abspath(task_dir), name), os.path.join(tmp, name))
        shutil.copytree(os.path.join(handback, "kernel_src"), os.path.join(tmp, "kernel_src"), symlinks=True)
        cmd = [sys.executable, "unittest.py"]
        lock = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kernel_workflow", "scripts", "gpu_lock.sh")
        if gpu != "" and os.path.isfile(lock):
            cmd = ["bash", lock, str(gpu)] + cmd
        try:
            p = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=timeout)
            out, code = p.stdout + p.stderr, p.returncode
        except subprocess.TimeoutExpired:
            out, code = "", -1
        m, mm = SPEEDUP_RE.findall(out), MEM_RE.findall(out)
        return {"exit_code": code, "correctness": "pass" if code == 0 else "fail",
                "speedup": float(m[-1][1]) if m else 0.0, "extra_mem_mb": float(mm[-1]) if mm else None,
                "log_tail": out[-3000:]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check(task_dir, handback, run=False, gpu="", timeout=7200):
    problems, warnings = [], []
    rerun = None
    meta = _load(os.path.join(task_dir, "meta.json"), {})
    if not meta:
        problems.append(f"task dir has no readable meta.json: {task_dir}")
    ks = os.path.join(handback, "kernel_src")
    if not os.path.isdir(ks) or not os.listdir(ks):
        problems.append("kernel_src/ is missing or empty")
    else:
        for root, _, files in os.walk(ks):
            for f in files:
                if f.endswith(".py"):
                    try:
                        with open(os.path.join(root, f), "rb") as fh:
                            compile(fh.read(), os.path.join(root, f), "exec")
                    except (SyntaxError, ValueError) as e:
                        problems.append(f"{os.path.relpath(os.path.join(root, f), handback)} does not compile: {str(e)[:300]}")
        cf = ((meta or {}).get("candidate_bind") or {}).get("file") or ""
        if cf and not os.path.isfile(os.path.join(handback, cf)):
            problems.append(f"candidate_bind.file {cf} is not in the hand-back")
    sup = _load(os.path.join(handback, "support.json"))
    if not isinstance(sup, dict):
        problems.append("support.json is missing or not a JSON object")
    else:
        if not isinstance(sup.get("phases"), list) or not sup.get("phases"):
            problems.append("support.json: phases must be a non-empty list")
        if not isinstance(sup.get("refusals"), list):
            problems.append("support.json: refusals must be a list (empty when it engages everywhere)")
        if not (sup.get("m_range") or sup.get("widths")):
            problems.append("support.json: give m_range or widths (where the implementation engages)")
        need = _ranks(meta)
        if need > 1 and _ranks(sup) != need:
            problems.append(f"support.json: required_gpu_count must be {need}, the ranks the multi-rank UT runs "
                            f"(got {sup.get('required_gpu_count')})")
    notes = os.path.join(handback, "notes.md")
    if not os.path.isfile(notes) or os.path.getsize(notes) == 0:
        problems.append("notes.md is missing or empty")
    digest = candidate_digest(ks) if os.path.isdir(ks) else ""
    ut = _load(os.path.join(handback, "ut_result.json"))
    if not problems and not (isinstance(ut, dict) and digest and ut.get("candidate_digest") == digest):
        # Missing, another candidate's or provisional evidence: re-verify THIS candidate instead of trusting it.
        why = ("ut_result.json is missing" if not isinstance(ut, dict) else
               "ut_result.json is provisional (no finalist re-test)" if ut.get("provisional") else
               "ut_result.json is not bound to this candidate (candidate_digest missing or different)")
        if gpu == "" and not run:
            problems.append(f"{why}, and no --gpu was given to re-verify it")
        else:
            warnings.append(f"{why}: re-ran the task's unittest on the hand-back")
            rerun = _run_unittest(task_dir, handback, gpu, timeout)
            _dump(os.path.join(handback, "ut_result.kf.json"), rerun)
            ut = {"source": "kf_rerun", "correctness": rerun["correctness"], "validation_status": rerun["correctness"],
                  "final_weighted": rerun["speedup"] or None, "extra_mem_mb": rerun["extra_mem_mb"],
                  "candidate_digest": digest}
            _dump(os.path.join(handback, "ut_result.json"), ut)
            if rerun["exit_code"] != 0:
                problems.append(f"re-verifying the hand-back with the task's unittest failed (exit {rerun['exit_code']})")
    sp = _speedup(ut)
    min_sp = float(((meta or {}).get("acceptance") or {}).get("min_speedup") or 0)
    if not isinstance(ut, dict):
        problems.append("ut_result.json is missing or not a JSON object")
    else:
        status = str(ut.get("correctness") or ut.get("validation_status") or "").lower()
        if status in FAILED:
            problems.append(f"ut_result.json does not report a passing UT (status {status or 'none'})")
        elif status == "flagged":
            warnings.append("the lane's director flagged its validation (could not fully re-verify it)")
        if not sp:
            problems.append("ut_result.json has no speedup")
        elif min_sp and sp < min_sp:
            problems.append(f"speedup {sp:.3f} is below meta.acceptance.min_speedup {min_sp}")
        budget, extra = _mem_budget(meta), _extra_mem(ut)
        if budget is not None and extra is not None and extra > budget:
            problems.append(f"extra device memory {extra:.0f} MB is above meta.acceptance.max_extra_mem_mb "
                            f"{budget:.0f} MB: the served process has no headroom for it (KV starvation / OOM)")
        elif budget is not None and extra is None:
            warnings.append("ut_result.json has no extra_mem_mb: the memory gate was not measured on this hand-back")
    if not os.path.isfile(os.path.join(task_dir, "controls", "controls.json")):
        warnings.append("the task dir has no controls/controls.json (UT built before the unified standard)")
    res = {"handback": handback, "speedup": sp, "candidate_digest": digest}
    if rerun is not None:
        res["rerun"] = {k: rerun[k] for k in ("exit_code", "correctness", "speedup", "extra_mem_mb")}
    elif run and not problems:
        kf = _run_unittest(task_dir, handback, gpu, timeout)
        _dump(os.path.join(handback, "ut_result.kf.json"), kf)
        res["rerun"] = {k: kf[k] for k in ("exit_code", "correctness", "speedup", "extra_mem_mb")}
        budget = _mem_budget(meta)
        if budget is not None and kf.get("extra_mem_mb") is not None and kf["extra_mem_mb"] > budget:
            problems.append(f"re-run: extra device memory {kf['extra_mem_mb']:.0f} MB is above "
                            f"meta.acceptance.max_extra_mem_mb {budget:.0f} MB")
        if kf["exit_code"] != 0:
            problems.append(f"re-running the task's unittest on the hand-back failed (exit {kf['exit_code']})")
        elif sp and kf["speedup"] and not (0.85 <= kf["speedup"] / sp <= 1.15):
            warnings.append(f"re-run speedup {kf['speedup']:.3f} differs from ut_result.json's {sp:.3f} by more than 15%")
    res.update({"ok": not problems, "problems": problems, "warnings": warnings})
    return res


def _loads(text, default):
    try:
        return json.loads(text)
    except ValueError:
        return default


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("assemble")
    a.add_argument("--task-dir", required=True)
    a.add_argument("--final-patch", default="")
    a.add_argument("--lane-result", default="{}", help="the kernel lane's return, as JSON")
    o = a.add_mutually_exclusive_group(required=True)
    o.add_argument("--out", help="the hand-back directory (emptied first)")
    o.add_argument("--out-root", help="assemble into <out-root>/<candidate_digest[:16]>")
    a.add_argument("--region", default="", help="the region's facts as JSON (phases, m_range, required_gpu_count): a lane that wrote "
                   "no support.json gets one derived from them")
    a.add_argument("--check", action="store_true", help="check the assembled hand-back too")
    a.add_argument("--gpu", default="", help="gpu_lock.sh spec (an id or group:<ids>) to re-verify unbound evidence on")
    a.add_argument("--timeout", type=int, default=7200)
    c = sub.add_parser("check")
    c.add_argument("--task-dir", required=True)
    c.add_argument("--handback", required=True)
    c.add_argument("--run", action="store_true", help="re-run the task's unittest on the hand-back")
    c.add_argument("--gpu", default="")
    c.add_argument("--timeout", type=int, default=7200)
    args = ap.parse_args(argv)
    if args.cmd == "assemble":
        lane, region = _loads(args.lane_result or "{}", {}), _loads(args.region, None) if args.region else None
        res = assemble(args.task_dir, args.final_patch, lane, args.out, region, args.out_root)
        if args.check and res["ok"]:
            chk = check(args.task_dir, res["handback"], gpu=args.gpu, timeout=args.timeout)
            res = {**chk, "warnings": res["warnings"] + chk["warnings"]}
    else:
        res = check(args.task_dir, args.handback, args.run, args.gpu, args.timeout)
    print(json.dumps(res))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
