"""The LA judge manifest covers every judge file with current shas, pins the read-only mk_runtime files, accepts the
branch's UT manifest, and is pinned (AUTONOMY.md)."""
import hashlib
import json
import os

from conftest import JUDGE, KUT, LA

import cold_verify as cv


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_manifest_covers_every_file():
    code, probs, man = cv.selfcheck()
    assert code == 0, probs
    for n in os.listdir(JUDGE):
        if n.endswith(".py"):
            assert f"judge/{n}" in man["files"]
    for rel in ("runtime/mk_runtime/probe.py", "runtime/mk_runtime/sites.py", "runtime/mk_runtime/guard.py"):
        assert man["files"].get(rel) == _sha(os.path.join(LA, rel))


def test_accepts_branch_ut_manifest():
    man = json.load(open(os.path.join(JUDGE, "manifest.json")))
    assert _sha(os.path.join(KUT, "layer", "judge", "manifest.json")) in man["accepts_ut_manifest"]


def test_manifest_pinned():
    man = json.load(open(os.path.join(JUDGE, "manifest.json")))
    assert cv.judge_signed(man), man.get("signed")


def test_manifest_pins_every_claims_runtime_file():
    """MKREJUDGE4: every mk_runtime file a hand-back must carry byte-identical (handback_check.CLAIMS_RUNTIME, incl.
    MKCTX1's opaque.py) is pinned with its current sha: the gate compares against the judge's copy, so an unpinned
    copy could change the accepted run-time behaviour without a re-pin."""
    import handback_check as hc
    man = json.load(open(os.path.join(JUDGE, "manifest.json")))
    for f in hc.CLAIMS_RUNTIME:
        rel = f"runtime/mk_runtime/{f}"
        assert man["files"].get(rel) == _sha(os.path.join(LA, rel)), rel


def test_manifest_pins_every_shared_runtime_file():
    """MKREJUDGE4 (review): the direct gate holds EVERY kernel_src/mk_runtime/*.py to the shared runtime's bytes
    (shape check) and the hand-back drafter legs compare step_draft.py: every runtime/mk_runtime/*.py is pinned."""
    import glob
    man = json.load(open(os.path.join(JUDGE, "manifest.json")))
    for p in sorted(glob.glob(os.path.join(LA, "runtime", "mk_runtime", "*.py"))):
        rel = os.path.relpath(p, LA)
        assert man["files"].get(rel) == _sha(p), rel
