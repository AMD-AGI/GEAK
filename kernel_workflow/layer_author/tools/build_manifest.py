#!/usr/bin/env python3
"""(Re)build kernel_workflow/layer_author/judge/manifest.json (UNPINNED tool).

Pins every judge/*.py, judge/CONSTANTS.json, judge/CONSTANTS.md and the mk_runtime files the judge imports
(runtime/mk_runtime/{probe,sites,guard,claims,bind}.py), the model-build recipes (knowledge/framework_views) and the
EXTERNAL_PINNED files outside LA (MKFIX7: e2e_workflow/scripts/overlay_setup.py); ``accepts_ut_manifest`` = the sha of the kernel-ut layer manifest on the
branch (plus ``--accept-ut <sha>`` extras). The ``signed`` block: ``--pin-by <who> --pin-review <ref>`` writes a pin
(AUTONOMY.md: the session that finishes the judge pins it); otherwise ``UNSIGNED_DEV`` unless ``--keep-signed`` and
nothing changed. Usage: python3 -B tools/build_manifest.py [--check] [--pin-by S --pin-review R]
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEAK = os.path.abspath(os.path.join(LA, "..", ".."))
MANIFEST = os.path.join(LA, "judge", "manifest.json")
UT_MANIFEST = os.path.join(GEAK, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut", "layer",
                           "judge", "manifest.json")
RUNTIME_PINNED = ("runtime/mk_runtime/probe.py", "runtime/mk_runtime/sites.py", "runtime/mk_runtime/guard.py",
                  "runtime/mk_runtime/claims.py", "runtime/mk_runtime/bind.py", "runtime/mk_runtime/step.py",
                  "runtime/mk_runtime/__init__.py", "runtime/mk_runtime/opaque.py")    # MKHAND1: the gate compares the hand-back's copies with these (MKCTX1 / MKREJUDGE4: + opaque.py)
RECIPES_GLOB = ("knowledge/framework_views/model_build_lib.py", "knowledge/framework_views/*_model_build.py",
                "knowledge/framework_views/*/model_build.py", "knowledge/framework_views/*/cpu_patches.py",
                "knowledge/framework_views/*/step_view.py")      # the reference context readers (review B-2)
# MKFIX7 review M3: files outside LA the judge runs and whose bytes decide what it measures, pinned explicitly (paths
# relative to the GEAK root; the manifest key is relative to LA like every other entry, e.g. ``../../e2e_workflow/...``).
# overlay_setup.py writes the sitecustomize of the deployed-mode leg's served overlay (census installer REQUIRED and
# before the hand-back's declared bind): deployed_leg.evaluate holds the recorded sha to this pin.
EXTERNAL_PINNED = ("e2e_workflow/scripts/overlay_setup.py",)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def build(extra_ut=()):
    files = {}
    jd = os.path.join(LA, "judge")
    for n in sorted(os.listdir(jd)):
        if n.endswith(".py") or n in ("CONSTANTS.json", "CONSTANTS.md"):
            files[f"judge/{n}"] = sha(os.path.join(jd, n))
    import glob
    for rel in RUNTIME_PINNED:
        if os.path.isfile(os.path.join(LA, rel)):
            files[rel] = sha(os.path.join(LA, rel))
    # MKREJUDGE4 (review): the direct gate's shape check compares EVERY kernel_src/mk_runtime/*.py with the shared
    # runtime (direct_gate) and the drafter legs compare step_draft.py: all of them are pinned
    for p in sorted(glob.glob(os.path.join(LA, "runtime", "mk_runtime", "*.py"))):
        files[os.path.relpath(p, LA)] = sha(p)
    for g in RECIPES_GLOB:      # MKHAND1: the model-build recipes the hand-back gate runs
        for p in sorted(glob.glob(os.path.join(LA, g))):
            files[os.path.relpath(p, LA)] = sha(p)
    for rel in EXTERNAL_PINNED:      # MKFIX7 review M3: never optional (a missing file fails the build)
        p = os.path.join(GEAK, rel)
        files[os.path.relpath(p, LA)] = sha(p)
    accepts = sorted({sha(UT_MANIFEST)} | set(extra_ut))
    return {"schema": "mk.judge_manifest/1", "module": "layer_author", "version": "1.0.0-s3", "files": files,
            "constants_sha": files.get("judge/CONSTANTS.md"), "accepts_ut_manifest": accepts,
            "extracted_from": "feat/geak_monokernel_pr@044c6464"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 when the manifest on disk is stale")
    ap.add_argument("--keep-signed", action="store_true")
    ap.add_argument("--accept-ut", action="append", default=[])
    ap.add_argument("--pin-by")
    ap.add_argument("--pin-review", default="")
    a = ap.parse_args(argv)
    new = build(a.accept_ut)
    old = {}
    if os.path.isfile(MANIFEST):
        with open(MANIFEST) as fh:
            old = json.load(fh)
    keys = ("files", "accepts_ut_manifest")
    same = {k: old.get(k) for k in keys} == {k: new[k] for k in keys}
    if a.check:
        print("MANIFEST: current" if same else "MANIFEST: stale")
        return 0 if same else 1
    if a.pin_by:
        new["signed"] = {"status": "PINNED", "by": a.pin_by, "review": a.pin_review,
                         "date": datetime.date.today().isoformat()}
    elif a.keep_signed and same and old.get("signed"):
        new["signed"] = old["signed"]
    else:
        new["signed"] = {"status": "UNSIGNED_DEV", "by": None, "date": None, "review": None}
    with open(MANIFEST + ".tmp", "w") as fh:
        json.dump(new, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(MANIFEST + ".tmp", MANIFEST)
    print(f"MANIFEST: {len(new['files'])} files, accepts {len(new['accepts_ut_manifest'])} UT manifest(s) -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
