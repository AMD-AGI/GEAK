"""MKSLIM4-C: the retirement condition of knowledge/op_templates/legacy_fields.json is checkable --
skills/layer-direct/tools/legacy_fields_report.py exits 0 exactly when no frozen task under the roots has an
undeclared KV handle class (and none is unreadable) and no prepared workspace used --legacy-fields."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import pytest

import direct_fakes as F

TOOL = os.path.join(F.LA, "skills", "layer-direct", "tools", "legacy_fields_report.py")
LEGACY = os.path.join(F.LA, "knowledge", "op_templates", "legacy_fields.json")
KUT_TOOLS = os.path.join(F.REPO if hasattr(F, "REPO") else os.path.dirname(os.path.dirname(F.LA)),
                         "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut", "layer", "tools")


def _tool():
    spec = importlib.util.spec_from_file_location("_t4_legacy_report", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _task(root, rel, hooks=None, overlay=None):
    d = root / rel
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"schema": "mk.layer_task/1"}))
    if hooks is not None:
        (d / "hooks").mkdir()
        for name, src in hooks.items():
            (d / "hooks" / name).write_text(src)
        if overlay is not None:
            (d / "hooks" / "mk_fields.json").write_text(json.dumps({"schema": "mk.fields/1", "classes": overlay}))
    return str(d)


DECL = "class DecodeKV:\n    mk_fields = {'cache': 'cache'}\n\n\nclass VerifyKV(DecodeKV):\n    pass\n"
UNDECL = "class DecodeKV:\n    def __init__(self):\n        self.cache = None\n\n\nclass VerifyKV(DecodeKV):\n    pass\n"


def _snapshot(root):
    out = {}
    for dp, _ds, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            out[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def test_statuses_and_exit_code(tmp_path):
    T = _tool()
    root = tmp_path / "runs"
    a = _task(root, "A/task", {"cases.py": DECL})
    b = _task(root, "B/task", {"cases.py": UNDECL})
    c = _task(root, "C/task", {"cases.py": UNDECL}, overlay={"DecodeKV": {"cache": "cache"}})
    d = _task(root, "D/task")
    e = _task(root, "E/task", {"util.py": "X = 1\n"})
    _task(root, "B/task/verdict/direct.r0.snapshot/side", {"cases.py": UNDECL})      # archival: excluded
    ws = root / "B" / "direct"
    ws.mkdir()
    (ws / "prepare.json").write_text(json.dumps({"fields": {"legacy": True}}))
    before = _snapshot(root)
    rep = T.scan([str(root)])
    assert rep["tasks"][a] == ("declared", ["DecodeKV", "VerifyKV"])
    assert rep["tasks"][b] == ("needs_legacy", ["DecodeKV", "VerifyKV"])
    assert rep["tasks"][c] == ("declared", ["DecodeKV", "VerifyKV"])            # VerifyKV inherits the overlay's
    assert rep["tasks"][d][0] == "unknown" and rep["tasks"][e] == ("no_handles", "")
    assert rep["blocking_tasks"] == sorted([b, d]) and rep["legacy_workspaces"] == [str(ws)]
    assert len(rep["excluded"]) == 1 and not rep["retire"]
    assert T.main(["--roots", str(root)]) == 1
    # the blockers resolved (re-frozen with declared hooks, workspace re-prepared without legacy): exit 0
    (root / "B" / "task" / "hooks" / "cases.py").write_text(DECL)
    os.remove(os.path.join(d, "meta.json"))
    (ws / "prepare.json").write_text(json.dumps({"fields": {"legacy": False}}))
    assert T.scan([str(root)])["retire"] is True
    assert T.main(["--roots", str(root)]) == 0
    after = _snapshot(root)
    assert set(after) == set(before) - {os.path.join(d, "meta.json")}         # read-only (only this test edited)


def test_example_hooks_are_declared(tmp_path):
    """The in-tree example hooks (vendor_hooks) declare mk_fields on every KV handle: a task frozen from them never
    needs the legacy names."""
    T = _tool()
    root = tmp_path / "runs"
    for fw in ("vllm", "sglang"):
        task = _task(root, f"{fw}/task")
        r = subprocess.run([sys.executable, "-B", os.path.join(KUT_TOOLS, "vendor_hooks.py"), "--fw", fw, "--task",
                            task], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        assert r.returncode == 0, r.stderr
        st, got = T.scan([str(root)])["tasks"][task]
        assert st == "declared" and "DecodeKV" in got, (fw, st, got)


def test_condition_is_recorded_with_the_table():
    doc = json.load(open(LEGACY))
    blk = doc["retire_when"]
    assert "MKSLIM4-C" in blk["decision"] and "legacy_fields_report.py" in blk["condition"]
    assert blk["roots"] and all(not os.path.isabs(r) for r in blk["roots"])     # repo-relative
    T = _tool()
    assert T.default_roots() == [os.path.normpath(os.path.join(T.REPO, r)) for r in blk["roots"]]
    assert set(doc) == {"schema", "deprecated", "retire_when", "ops"}


@pytest.mark.skipif(not os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(F.LA)), os.pardir, "runs")),
                    reason="no $S/runs next to this checkout")
def test_real_roots_report_runs():
    r = subprocess.run([sys.executable, "-B", TOOL], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode in (0, 1), r.stderr
    assert "LEGACY_FIELDS_RETIRE: " in r.stdout
