"""Knowledge / runtime copies (S3.3, migration_knowledge_runtime.md §1-§2): byte-equal to OLD 044c6464 when the OLD
tree is present, and equal to the counts / tree shas recorded in knowledge/PROVENANCE.md."""
import hashlib
import os
import re

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD_LAYER = "kernel_workflow/layer"


def _listing(root):
    lines = []
    for d, ds, fs in os.walk(root):
        ds[:] = sorted(x for x in ds if x != "__pycache__")
        for f in sorted(fs):
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                lines.append(f"{os.path.relpath(p, root)} {hashlib.sha256(fh.read()).hexdigest()}\n")
    return sorted(lines)


def _provenance():
    with open(os.path.join(LA, "knowledge", "PROVENANCE.md")) as fh:
        text = fh.read()
    rows = re.findall(r"^\| `([^`]+)` \| `([^`]+)` \| (dir|file) \| (\d+) \| (\d+) \| `([0-9a-f]{64})` \|$", text, re.M)
    assert len(rows) >= 10, "PROVENANCE.md table not found"
    return rows


def test_provenance_matches_copies():
    for copy, _src, kind, n, nlines, sha in _provenance():
        p = os.path.join(LA, copy)
        if kind == "dir":
            lines = _listing(p)
            got_lines = 0
            for ln in lines:
                with open(os.path.join(p, ln.rsplit(" ", 1)[0]), "rb") as fh:
                    got_lines += fh.read().count(b"\n")
            assert len(lines) == int(n), copy
            assert got_lines == int(nlines), copy
            assert hashlib.sha256("".join(lines).encode()).hexdigest() == sha, copy
        else:
            with open(p, "rb") as fh:
                b = fh.read()
            assert hashlib.sha256(b).hexdigest() == sha, copy
            assert b.count(b"\n") == int(nlines), copy


def test_copies_byte_equal_old(old_tree):
    for copy, src, kind, _n, _nl, _sha in _provenance():
        a, b = os.path.join(LA, copy), os.path.join(old_tree, src)
        if kind == "file":
            with open(a, "rb") as fa, open(b, "rb") as fb:
                assert fa.read() == fb.read(), copy
            continue
        assert _listing(a) == _listing(b), f"{copy} differs from {src}"


def test_runtime_files_present():
    names = sorted(os.listdir(os.path.join(LA, "runtime", "mk_runtime")))
    for f in ("__init__.py", "abi.py", "desc.py", "device.py", "guard.py", "host.py", "probe.py", "scratch.py",
              "selftest_kernels.py", "sites.py", "stage_io.py", "step.py"):
        assert f in names, f


@pytest.mark.parametrize("gone", ["monokernel_optimize_addendum.md", "stage_author_addendum.md",
                                  "overlay_revocations.json", "contract_doctor", "freeze_doctor"])
def test_not_carried(gone):
    assert not os.path.exists(os.path.join(LA, "knowledge", gone))
