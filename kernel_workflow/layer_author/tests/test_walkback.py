"""walkback.py (judge_specs §8): the optimize acceptance walk, with an injected optimize gate (CPU)."""
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))

import handback_lib  # noqa: E402
import hb_fixture as FX  # noqa: E402
import walkback as WB  # noqa: E402


class NoVerdict(Exception):
    """Named as direct_gate.NoVerdict: walkback matches the class name."""


class FakeGate:
    """tree_sha = the judge's rule; candidate_ws = task copy + kernel_src + meta_patch; check = a scripted verdict."""

    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.checked = []

    tree_sha = staticmethod(handback_lib.tree_sha)

    @staticmethod
    def candidate_ws(task, ks, dst, patch):
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(task, dst, ignore=shutil.ignore_patterns("kernel_src"))
        shutil.copytree(ks, os.path.join(dst, "kernel_src"))
        m = FX.r(os.path.join(dst, "meta.json"))
        for k, v in patch.items():
            cur = m
            *head, last = k.split(".")
            for h in head:
                cur = cur.setdefault(h, {})
            cur[last] = v
        os.remove(os.path.join(dst, "meta.json"))
        FX.w(os.path.join(dst, "meta.json"), m)
        return dst

    def check(self, task, ws, *, phase, contract, meta_patch, work, gpu_ids, **kw):
        assert phase == "optimize"
        self.checked.append({"task": task, "ws": ws, "meta": FX.r(os.path.join(ws, "meta.json")),
                             "kernel": open(os.path.join(ws, "kernel_src", f"mk_{FX.KIND}.py")).read()})
        v = self.verdicts.pop(0)
        if isinstance(v, Exception):
            raise v
        return v


def _cands(root, n, seed_dir=None):
    out = []
    for i in range(n):
        ks = FX.kernel_src(os.path.join(root, f"c{i}", "kernel_src"), extra=f"# variant {i}\n")
        out.append({"label": f"c{i}", "commit": f"{i:040d}", "kernel_src": ks})
    if seed_dir:
        out.append({"label": "seed", "commit": "s" * 40, "kernel_src": seed_dir})
    return out


@pytest.fixture
def env(tmp_path):
    task = FX.make_task(str(tmp_path))
    seed = FX.kernel_src(str(tmp_path / "seed" / "kernel_src"))
    return {"task": task, "seed": seed, "seed_sha": handback_lib.tree_sha(seed), "root": str(tmp_path)}


def _walk(env, cands, gate, **kw):
    return WB.walkback(env["task"], cands, os.path.join(env["root"], "wb"), seed_sha=env["seed_sha"],
                       meta_patch=FX.META_PATCH, contract=None, gpu_ids="0,1", gate=gate, **kw)


OK = {"ok": True, "problems": [], "warnings": [], "speedup": 1.4, "launches_per_layer": 1}
FAIL = {"ok": False, "problems": ["L1: CORRECTNESS: FAIL"], "warnings": [], "speedup": None}


def test_first_passing_wins(env):
    g = FakeGate([FAIL, OK, OK])
    r = _walk(env, _cands(env["root"], 3), g)
    assert r["ok"] and r["status"] == "accepted"
    assert r["winner"]["label"] == "c1" and r["walked_back"] == 1
    assert len(g.checked) == 2 and r["problems"] == []


def test_reached_seed_stops(env):
    g = FakeGate([FAIL])
    r = _walk(env, _cands(env["root"], 1, seed_dir=env["seed"]) + _cands(env["root"] + "/x", 1), g)
    assert r["reached_seed"] and r["status"] == "unchanged" and r["ok"]
    assert r["winner"] is None and len(g.checked) == 1


def test_seed_first_is_unchanged(env):
    g = FakeGate([])
    r = _walk(env, [{"label": "worktree", "commit": None, "kernel_src": env["seed"]}], g)
    assert r["status"] == "unchanged" and r["ok"] and not g.checked


def test_no_verdict_stops_without_winner(env):
    g = FakeGate([NoVerdict("GPU lock not acquired"), OK])
    r = _walk(env, _cands(env["root"], 2), g)
    assert r["status"] == "no_verdict" and not r["ok"] and r["winner"] is None and r["no_verdict"]
    assert len(g.checked) == 1
    g = FakeGate([dict(FAIL, no_verdict=True), OK])
    r = _walk(env, _cands(env["root"] + "/b", 2), g)
    assert r["status"] == "no_verdict" and r["winner"] is None


def test_other_exception_is_raised(env):
    g = FakeGate([KeyError("bug")])
    with pytest.raises(KeyError):
        _walk(env, _cands(env["root"], 1), g)


def test_rejected_keeps_seed(env):
    g = FakeGate([FAIL, FAIL])
    r = _walk(env, _cands(env["root"], 2), g)
    assert r["status"] == "rejected" and not r["ok"] and r["problems"]


def test_judged_on_original_task_plus_patch(env):
    g = FakeGate([OK])
    cands = _cands(env["root"], 1)
    _walk(env, cands, g)
    c = g.checked[0]
    assert c["task"] == os.path.abspath(env["task"])
    assert c["meta"]["tol"] == FX.META_PATCH["tol"]
    assert c["meta"]["numerics"]["layer_tol"] == FX.META_PATCH["numerics.layer_tol"]
    assert "# variant 0" in c["kernel"]
    frozen = FX.r(os.path.join(env["task"], "meta.json"))
    assert frozen["tol"] == 0.02            # the frozen task is never written (O-5)


def test_max_n(env):
    g = FakeGate([FAIL] * 6)
    r = _walk(env, _cands(env["root"], 6), g, max_n=4)
    assert len(r["tried"]) == 4 and r["status"] == "rejected"


def test_duplicates_skipped(env):
    a = FX.kernel_src(os.path.join(env["root"], "d0", "kernel_src"), extra="# same\n")
    b = FX.kernel_src(os.path.join(env["root"], "d1", "kernel_src"), extra="# same\n")
    g = FakeGate([FAIL])
    r = _walk(env, [{"label": "a", "commit": None, "kernel_src": a}, {"label": "b", "commit": "1" * 40,
                                                                        "kernel_src": b}], g)
    assert len(g.checked) == 1 and len(r["tried"]) == 1


def test_missing_seed_sha_is_rejected(env):
    r = WB.walkback(env["task"], [], os.path.join(env["root"], "wb"), seed_sha=None, meta_patch={}, contract=None,
                    gpu_ids="0,1", gate=FakeGate([]))
    assert not r["ok"] and r["problems"]


def test_export_candidates_git(tmp_path):
    lane = tmp_path / "lane"
    ks = FX.kernel_src(str(lane / "kernel_src"))
    run = lambda *a: subprocess.run(["git", "-C", str(lane)] + list(a), check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c1")
    with open(os.path.join(ks, f"mk_{FX.KIND}.py"), "a") as fh:
        fh.write("# r2\n")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "c2")
    with open(os.path.join(ks, f"mk_{FX.KIND}.py"), "a") as fh:
        fh.write("# dirty\n")
    cands = WB.export_candidates(str(lane), str(tmp_path / "snap"), 4)
    assert [c["label"] for c in cands][0] == "worktree" and len(cands) == 3
    assert all(c["kernel_src"] and os.path.isdir(c["kernel_src"]) for c in cands)
    assert "# dirty" in open(os.path.join(cands[0]["kernel_src"], f"mk_{FX.KIND}.py")).read()
    assert "# r2" in open(os.path.join(cands[1]["kernel_src"], f"mk_{FX.KIND}.py")).read()
    assert "# r2" not in open(os.path.join(cands[2]["kernel_src"], f"mk_{FX.KIND}.py")).read()
    assert json.load(open(tmp_path / "snap" / "candidates.json"))[0]["label"] == "worktree"
    assert len(WB.export_candidates(str(lane), str(tmp_path / "snap1"), 1)) == 2


def test_walkback_walk_limit_from_constants():
    assert WB.OPTIMIZE_WALKBACK_MAX == 4
