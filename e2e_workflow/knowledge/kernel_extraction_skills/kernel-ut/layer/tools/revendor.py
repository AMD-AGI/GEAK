#!/usr/bin/env python3
"""Re-vendor an UNLOCKED layer task after a judge change (UNPINNED method tool; MKREJUDGE3 INCIDENT-2: scaffold.py
refuses an existing task and `run --from generate` re-pins meta.judge but never re-copies mk_ut/).

Copies exactly the manifest-pinned bytes, nothing else:
  * mk_ut/<f> for every ut_gates.VENDORED file whose sha != manifest files["judge/<f>"]  (source: judge/<f>, whose
    own sha must equal the manifest's: a dirty judge tree is refused)
  * run/family.json := families/<meta.family.id>.json when its sha != manifest families[id] (source sha must equal
    the manifest's), and meta.family.sha256 := that sha -- the same value scaffold.py writes (`{"id", "sha256":
    sha256(families/<id>.json)}`); no other meta key is touched (checked after the write)
  * --iface-regen: run/layer_iface.json := layer/tools/write_iface.py output (computed on a scratch copy) ONLY when
    the result differs from the live file in {refusals_checked, family_sha, _port} alone and every refusal is
    {holds: false} with evidence; else refuse (a human / the extractor evaluates refusals, never this tool)
Refuses (exit 2, nothing written) when: the task is locked (verdict/ exists), mk_ut/ holds files outside VENDORED +
__init__.py (or __init__.py is not empty), unittest.py != task_template/unittest.py, meta.family.sha256 != the live
run/family.json (inconsistent before), the family id of run/family.json != meta.family.id.
Every replacement is write-new + os.replace (never in place: the old UT snapshot hard-links task files); the new
file keeps the old file's mode. Records before / after sha of every touched file to --record (JSON).
After it: `mkut run --from generate` (re-pins meta.judge.mk_ut_sha + meta.integrity; smoke rebuilds the reference,
whose cache key covers mk_ut/; facts stay the capture's: facts_writer GENERATOR_PINS exclude mk_ut/).
MKDRAFT5-4: with nothing to copy but meta.judge.ut_manifest_sha another judge's (a step after revendor skipped
generate), it prints that generate step (``ut_gates.generate_hint``, the static step's own hint): it never re-pins
meta.judge itself (the re-judge is never skipped, MKREJUDGE3-1).

  python3 -B layer/tools/revendor.py --task T [--record out.json] [--apply] [--iface-regen] [--layer <kernel-ut/layer>]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def replace_file(dst, src_bytes):
    """write-new + rename in dst's directory; keeps dst's mode (a hard link to dst elsewhere keeps the old bytes)."""
    mode = os.stat(dst).st_mode & 0o777 if os.path.exists(dst) else 0o444
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dst), prefix="." + os.path.basename(dst) + ".revendor.")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(src_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, dst)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--task", required=True)
    ap.add_argument("--record", default=os.devnull, help="JSON record (before / after sha); never inside the task")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--iface-regen", action="store_true")
    a = ap.parse_args()
    L, task = os.path.abspath(a.layer), os.path.abspath(a.task)
    sys.path.insert(0, os.path.join(L, "judge"))
    import ut_gates  # noqa: E402  (VENDORED, the manifest path: the judge's own definitions, not a copy)
    man_p = ut_gates.MANIFEST_PATH
    man = json.load(open(man_p))
    errs, plan = [], []
    if os.path.exists(os.path.join(task, "verdict")):
        errs.append("task is locked (verdict/ exists): a deliberate re-freeze moves verdict/ first")
    d = os.path.join(task, "mk_ut")
    extra = sorted(set(os.listdir(d)) - set(ut_gates.VENDORED) - {"__init__.py", "__pycache__"})
    if extra:
        errs.append(f"mk_ut/ holds non-vendored files {extra}")
    init = os.path.join(d, "__init__.py")
    if not os.path.isfile(init) or os.path.getsize(init):
        errs.append("mk_ut/__init__.py missing or not empty")
    tmpl = os.path.join(L, "task_template", "unittest.py")
    if sha(os.path.join(task, "unittest.py")) != sha(tmpl):
        errs.append("unittest.py != task_template/unittest.py (not this tool's business: refuse)")
    for f in ut_gates.VENDORED:
        want = man["files"].get(f"judge/{f}")
        src = os.path.join(L, "judge", f)
        if want is None or sha(src) != want:
            errs.append(f"judge/{f} on disk != manifest (dirty judge tree): refuse")
            continue
        dst = os.path.join(d, f)
        have = sha(dst) if os.path.isfile(dst) else None
        if have != want:
            plan.append({"file": f"mk_ut/{f}", "src": src, "before": have, "after": want})
    meta_p = os.path.join(task, "meta.json")
    meta = json.load(open(meta_p))
    fm = meta.get("family") or {}
    fid, fam_p = fm.get("id"), os.path.join(task, "run", "family.json")
    fam_have = sha(fam_p)
    if fm.get("sha256") != fam_have:
        errs.append(f"meta.family.sha256 {str(fm.get('sha256'))[:12]} != run/family.json {fam_have[:12]} before: refuse")
    if json.load(open(fam_p)).get("family") != fid:
        errs.append(f"run/family.json family != meta.family.id {fid!r}")
    fam_want = (man.get("families") or {}).get(fid)
    fam_src = os.path.join(L, "families", f"{fid}.json")
    if fam_want is None or sha(fam_src) != fam_want:
        errs.append(f"families/{fid}.json on disk != manifest families[{fid}] (or absent): refuse")
    elif fam_have != fam_want:
        plan.append({"file": "run/family.json", "src": fam_src, "before": fam_have, "after": fam_want})
    rec = {"tool": os.path.abspath(__file__), "tool_sha": sha(os.path.abspath(__file__)), "task": task,
           "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "manifest": man_p, "manifest_sha": sha(man_p),
           "apply": a.apply, "refused": errs, "plan": [{k: v for k, v in p.items() if k != "src"} for p in plan]}
    if errs:
        rec["result"] = "REFUSED"
        json.dump(rec, open(a.record, "w"), indent=1)
        print("REVENDOR: REFUSED\n  " + "\n  ".join(errs))
        return 2
    fam_changes = any(p["file"] == "run/family.json" for p in plan)
    iface_new = None
    if a.iface_regen:
        # write_iface on a scratch copy of what it reads, with the post-revendor family
        scr = tempfile.mkdtemp(prefix="revendor_iface_")
        try:
            for n in ("meta.json", "freeze_spec.json", "cases.json", "layer_hooks.py"):
                if os.path.isfile(os.path.join(task, n)):
                    shutil.copy(os.path.join(task, n), scr)
            for n in ("run", "facts", "controls", "hooks"):
                if os.path.isdir(os.path.join(task, n)):
                    shutil.copytree(os.path.join(task, n), os.path.join(scr, n))
            os.chmod(os.path.join(scr, "run"), 0o755)
            os.chmod(os.path.join(scr, "run", "family.json"), 0o644)
            shutil.copyfile(fam_src, os.path.join(scr, "run", "family.json"))
            os.chmod(os.path.join(scr, "run", "layer_iface.json"), 0o644)
            r = subprocess.run([sys.executable, "-B", os.path.join(L, "tools", "write_iface.py"), "--task", scr],
                               capture_output=True, text=True, cwd=scr)
            rec["write_iface"] = {"rc": r.returncode, "out": (r.stdout + r.stderr)[-2000:]}
            if r.returncode:
                errs.append(f"write_iface rc {r.returncode}")
            else:
                iface_new = open(os.path.join(scr, "run", "layer_iface.json"), "rb").read()
        finally:
            shutil.rmtree(scr, ignore_errors=True)
        if iface_new is not None:
            old_i = json.load(open(os.path.join(task, "run", "layer_iface.json")))
            new_i = json.loads(iface_new)
            diff = sorted(k for k in set(old_i) | set(new_i) if old_i.get(k) != new_i.get(k))
            rec["iface_diff_keys"] = diff
            if set(diff) - {"refusals_checked", "family_sha", "_port"}:
                errs.append(f"write_iface output differs beyond refusals/family_sha/_port: {diff}")
            bad = [r for r in new_i.get("refusals_checked") or []
                   if r.get("holds") is not False or not str(r.get("evidence") or "").strip()
                   or str(r.get("evidence")).startswith(("TODO", "carried"))]
            if bad:
                errs.append(f"refusals not evaluated false with evidence: {bad}")
            rec["refusals_new"] = new_i.get("refusals_checked")
            ip = os.path.join(task, "run", "layer_iface.json")
            if "refusals_checked" in diff or "family_sha" in diff:
                plan.append({"file": "run/layer_iface.json", "bytes": iface_new, "before": sha(ip),
                             "after": hashlib.sha256(iface_new).hexdigest()})
        if errs:
            rec["result"] = "REFUSED"
            rec["refused"] = errs
            json.dump(rec, open(a.record, "w"), indent=1, default=str)
            print("REVENDOR: REFUSED\n  " + "\n  ".join(errs))
            return 2
    rec["plan"] = [{k: v for k, v in p.items() if k not in ("src", "bytes")} for p in plan]
    # MKDRAFT5-4: name the step after this one -- the static hint's own text (ut_gates.generate_hint) when nothing
    # is left to copy but meta.judge is another judge's (the generate step re-pins it and re-runs every later step)
    js = (meta.get("judge") or {}).get("ut_manifest_sha") if isinstance(meta.get("judge"), dict) else None
    nxt = ut_gates.generate_hint(task).strip(" []") if not plan and js is not None and js != sha(man_p) else ""
    rec["next"] = nxt or None
    if not a.apply:
        rec["result"] = "DRY"
        json.dump(rec, open(a.record, "w"), indent=1, default=str)
        print("REVENDOR: DRY " + json.dumps(rec["plan"]) + (f"\n  {nxt}" if nxt else ""))
        return 0
    meta_before = sha(meta_p)
    for p in plan:
        data = p.get("bytes") if "bytes" in p else open(p["src"], "rb").read()
        replace_file(os.path.join(task, p["file"]), data)
        got = sha(os.path.join(task, p["file"]))
        if got != p["after"]:
            raise SystemExit(f"REVENDOR: {p['file']} sha {got} != {p['after']} after the write")
    if fam_changes:
        m2 = dict(meta, family={"id": fid, "sha256": sha(fam_p)})
        # the judge's writer format (cold_verify.write_json_atomic: indent 1, sorted keys); generate rewrites it anyway
        replace_file(meta_p, json.dumps(m2, indent=1, sort_keys=True, default=str).encode())
        chk = json.load(open(meta_p))
        if {k for k in set(chk) | set(meta) if chk.get(k) != meta.get(k)} != {"family"} or chk["family"] != {
                "id": fid, "sha256": fam_want}:
            raise SystemExit("REVENDOR: meta.json changed beyond meta.family.sha256")
        rec["meta"] = {"before": meta_before, "after": sha(meta_p), "family_sha256": [fm.get("sha256"), fam_want]}
    rec["result"] = "APPLIED"
    json.dump(rec, open(a.record, "w"), indent=1, default=str)
    print("REVENDOR: APPLIED " + json.dumps(rec["plan"]) + (" meta.family re-pinned" if fam_changes else "")
          + (f"\n  {nxt}" if nxt else "\n  next: mkut.py run --task <T> --gpu-ids <its TP group> --from generate "
             "(re-pins meta.judge / meta.integrity; never skip it)" if plan else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
