#!/usr/bin/env python3
"""(Re)build layer/judge/manifest.json (UNPINNED tool).

Pins: every judge/*.py and judge/CONSTANTS.json, mkut.py, task_template/unittest.py, families/*.json (+ schema).
The ``signed`` block is a human act (S1.7): this tool writes ``{"status": "UNSIGNED_DEV"}`` unless ``--keep-signed``
and the pinned shas did not change. Usage: python3 -B layer/tools/build_manifest.py [--check]
"""
import argparse
import hashlib
import json
import os
import sys

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(LAYER, "judge", "manifest.json")
RUNTIME = ("harness_lib.py", "leg_runner.py", "overlay_setup.py", "rank_exec.py", "compare.py", "synth_ref.py",
           "controls_rt.py", "family.py", "integrity.py", "CONSTANTS.json")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def build():
    files = {}
    jd = os.path.join(LAYER, "judge")
    for n in sorted(os.listdir(jd)):
        if n.endswith(".py") or n in ("CONSTANTS.json", "CONSTANTS.md"):
            files[f"judge/{n}"] = sha(os.path.join(jd, n))
    for rel in ("mkut.py", "task_template/unittest.py", "families/family.schema.json"):
        if os.path.isfile(os.path.join(LAYER, rel)):
            files[rel] = sha(os.path.join(LAYER, rel))
    fams = {}
    fd = os.path.join(LAYER, "families")
    for n in sorted(os.listdir(fd)):
        if n.endswith(".json") and n != "family.schema.json":
            fams[n[:-5]] = sha(os.path.join(fd, n))
    return {"schema": "mk.judge_manifest/1", "module": "kernel-ut/layer", "version": "1.0.0-s1",
            "files": files, "families": fams, "runtime": [f"judge/{f}" for f in RUNTIME],
            "extracted_from": "feat/geak_monokernel_pr@044c6464"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 when the manifest on disk is stale")
    ap.add_argument("--keep-signed", action="store_true")
    ap.add_argument("--pin-by", help="pin the manifest (AUTONOMY.md: the session that finishes the judge pins it)")
    ap.add_argument("--pin-review", default="")
    a = ap.parse_args(argv)
    new = build()
    old = {}
    if os.path.isfile(MANIFEST):
        with open(MANIFEST) as fh:
            old = json.load(fh)
    same = {k: old.get(k) for k in ("files", "families")} == {k: new[k] for k in ("files", "families")}
    if a.check:
        print("MANIFEST: current" if same else "MANIFEST: stale")
        return 0 if same else 1
    import datetime
    if a.pin_by:
        new["signed"] = {"status": "PINNED", "by": a.pin_by, "review": a.pin_review,
                         "date": datetime.date.today().isoformat()}
    else:
        new["signed"] = old.get("signed") if (a.keep_signed and same and old.get("signed")) else {
        "status": "UNSIGNED_DEV", "by": None, "date": None,
            "review": "$T/scratch/mks1d/40_migration_and_tests/signatures.md (S1.7: the user signs)"}
    with open(MANIFEST + ".tmp", "w") as fh:
        json.dump(new, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(MANIFEST + ".tmp", MANIFEST)
    print(f"MANIFEST: {len(new['files'])} files, {len(new['families'])} families -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
