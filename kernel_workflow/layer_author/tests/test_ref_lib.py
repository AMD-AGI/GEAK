"""ref_lib (check-refs) CPU tests: judge_specs §4 / test_plan §3."""
import ast
import inspect
import json
import os

import pytest
import torch

import contract_fake as CFK
import ref_lib as RL

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills", "layer-contract", "tools")


def test_compare_index_set_bad_zero():
    ref = RL.f64(torch.stack([torch.tensor([[3.0, 2.0, 1.0]]), torch.zeros(1, 3), torch.zeros(1, 3)], dim=1))
    ok, err = RL.compare(torch.tensor([[0, 1]]), ref, {"index_set": True})
    assert ok and err == 0.0
    ok, err = RL.compare(torch.tensor([[0, 2]]), ref, {"index_set": True})
    assert not ok and err > 0


def test_compare_exact_bytes():
    a = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    assert RL.compare(a, a.clone(), {"max_abs": 0.0}) == (True, 0.0)
    ok, err = RL.compare(a, torch.tensor([1.0, 2.5], dtype=torch.bfloat16), {"max_abs": 0.0})
    assert not ok and err > 0


def test_compare_rel_err_matches_old(old_tree):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_old_rsl", os.path.join(old_tree, "kernel_workflow/layer/scripts/ref_stage_lib.py"))
    old = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["_old_rsl"] = old
    spec.loader.exec_module(old)
    g = torch.Generator().manual_seed(1)
    for _ in range(10):
        a, b = torch.randn(17, 5, generator=g), torch.randn(17, 5, generator=g)
        assert RL.max_rel_err(a, b) == old.max_rel_err(a, b)
        assert RL.compare(a, b, {"tol": 0.5})[1] == old.max_rel_err(a, b)


def test_ref_lib_drift():
    """The judge's comparison half is byte-equal (AST) to the tools copy of ref_stage_lib.py (B-8)."""
    tools = ast.parse(open(os.path.join(TOOLS, "ref_stage_lib.py")).read())
    tdefs = {n.name: ast.unparse(n) for n in tools.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for name in ("Bound", "exact", "compose", "max_rel_err", "within", "f64", "index_set_violations",
                 "index_set_scores_err", "ar_rank_view", "_torch"):
        assert ast.unparse(ast.parse(inspect.getsource(getattr(RL, name))).body[0]) == tdefs[name], name


def test_check_plan_group_needs_numerics():
    stages = {"stages": [{"id": "a", "numerics": {"tol": 0.1}}, {"id": "b", "numerics": {"tol": 0.1}}]}

    class M:
        CHECKS = {"ab": {"stages": ["a", "b"], "run": lambda S, i: []},
                  "a": {"stages": ["a"], "run": lambda S, i: []}}
    plan, problems = RL.check_plan(stages, M)
    assert [p[0] for p in plan] == ["a"]
    assert any("needs its own composed `numerics`" in p for p in problems)


def test_check_refs_passes_on_fake(tmp_path):
    task, c = CFK.make_task(str(tmp_path)), CFK.make_contract(str(tmp_path))
    r = RL.check_refs(task, c)
    assert r["ok"], r["problems"]
    assert r["all_steps"] and r["steps"] == 4 and r["layer"]["ok"]
    assert r["j_p"]["J-P1"] == [] and r["ports"]
    assert open(os.path.join(c, "stages.json")).read()       # nothing written: no ref_check.json
    assert not os.path.exists(os.path.join(c, "ref_check.json"))


def test_layer_le_derived_all_steps(tmp_path):
    task, c = CFK.make_task(str(tmp_path)), CFK.make_contract(str(tmp_path), eps=0.05, stage_tol=0.1,
                                                              layer_derived=0.001)
    r = RL.check_refs(task, c)
    assert not r["ok"] and any("LAYER exceeds the derived envelope" in p for p in r["problems"])
    assert len(r["layer"]["failures"]) == 4


def test_stage_io_float64_finite():
    class S:
        ranks = [0]

        @staticmethod
        def step(r, i):
            return {"args": [torch.ones(2, 2)]}
    io = {"s1": {"inputs": lambda S, i, r: {"x": S.step(r, i)["args"][0]},
                 "ref": lambda S, i, X, r: (X[r]["x"].float(),), "native": lambda *a: None}}
    out = RL.check_stage_io(S, [{"id": "s1", "inputs": [{"name": "x"}], "outputs": [{"name": "y"}]}], io, [0])
    assert any("finite float64" in p for p in out["problems"])


def test_refs_cannot_read_captured_boundary(tmp_path):
    """N-4 / J-P1 at layer level: a LAYER that reads a captured intermediate boundary is a problem."""
    task = CFK.make_task(str(tmp_path))
    c = CFK.make_contract(str(tmp_path), layer=CFK.LAYER_READS_BOUNDARY)
    r = RL.check_refs(task, c)
    assert not r["ok"] and r["layer_reads"] == ["mlp"]
    assert any(p.startswith("N-4:") for p in r["problems"])


def test_captured_identity_required(tmp_path):
    """run_check refuses a `captured` that is not a tensor of the capture (anti self-check)."""
    task = CFK.make_task(str(tmp_path))
    S = RL.Session(task)
    res = RL.run_check(S, lambda S_, i: [(0, "y", torch.ones(4, 8), torch.ones(4, 8))], lambda n: {"tol": 1.0}, [0])
    assert not res["ok"] and "not a tensor of the capture" in res["errors"][0]


def test_steps_reader_roundtrip(tmp_path):
    task = CFK.make_task(str(tmp_path), steps=3)
    S = RL.StepsReader(task)
    assert S.n_steps == 3 and S.boundary(0, 1, "mlp")["out"].shape == (4, 8)
    assert S.is_captured(0, S.step(0, 2)["out"]) and not S.is_captured(0, torch.zeros(1))


def test_native_sources_missing_file(tmp_path):
    c = CFK.make_contract(str(tmp_path))
    with open(os.path.join(c, "native_sources.json"), "w") as fh:
        json.dump({"s1": [{"file": "/nonexistent/x.py", "symbol": "f", "what": "w"}]}, fh)
    p, w = RL.native_sources_problems(c)
    assert p and "not an existing absolute path" in p[0]


def test_judge_lib_pinned_vs_method():
    assert RL._lib().max_rel_err is RL.max_rel_err
    assert RL._lib().template_reads() is not None
