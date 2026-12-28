"""MKCA4-T16: mk_guard.json ``moe_topk_order`` only where the sorted-top-k patch can have changed the native layer.

The record was written whenever the regime env set MK_SORTED_MOE_TOPK (T16 / T13: dense layers, no router; the server
guard then refused every layer). Rule: dropped ONLY on the freeze's positive proof (facts/moe_topk.json, written by
the capture from every rank's live reference: patched, >= 1 target-layer call, 0 reads of the patched flag inside
them, no fused_moe module in the target layer); anything else keeps it. The hand-back gate refuses a mk_guard.json
of a sorting task without the record unless the frozen task carries that proof (a hand edit is no longer silent).
"""
import copy
import importlib.util
import json
import os
import sys

import pytest

import direct_fakes as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))
TOOLS = os.path.join(os.path.dirname(HERE), "skills", "layer-optimize", "tools")
sys.path.insert(0, TOOLS)

import hb_fixture as FX  # noqa: E402
import handback_check as HC  # noqa: E402
import pack_handback as PK  # noqa: E402

ENV = "MK_SORTED_MOE_TOPK"
RANK = {"env": "MK_SORTED_MOE_TOPK=1", "patched": True, "counting": True, "target_calls": 14, "flag_reads": 0,
        "flag_reads_process": 0, "moe_modules": [], "incomplete": False, "layer": "Qwen3_5DecoderLayer"}


def _pd():
    p = os.path.join(F.LA, "skills", "layer-direct", "tools", "prepare_direct.py")
    spec = importlib.util.spec_from_file_location("_t16_prepare_direct", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fact(n=1, **rank):
    return {"schema": "mk.moe_topk_fact/1", "env": "MK_SORTED_MOE_TOPK=1",
            "ranks": {str(r): dict(RANK, **rank) for r in range(n)}, "source": "test"}


def _task(tmp_path, env="1", tp=1, fct=None, raw=None):
    task = F.make_task(str(tmp_path))
    mp = os.path.join(task, "meta.json")
    m = json.load(open(mp))
    m["tp"] = tp
    if env is not None:
        m.setdefault("regime", {}).setdefault("env", {})[ENV] = env
    json.dump(m, open(mp, "w"))
    os.makedirs(os.path.join(task, "facts"), exist_ok=True)
    fp = os.path.join(task, "facts", "moe_topk.json")
    if raw is not None:
        open(fp, "w").write(raw)
    elif fct is not None:
        json.dump(fct, open(fp, "w"))
    return task


# ---- guard_doc ------------------------------------------------------------------------------------------------

def test_dense_layer_with_proof_gets_no_record(tmp_path):
    assert "moe_topk_order" not in _pd().guard_doc(_task(tmp_path, fct=fact()))


def test_dense_layer_with_proof_two_ranks(tmp_path):
    assert "moe_topk_order" not in _pd().guard_doc(_task(tmp_path, tp=2, fct=fact(2)))


def test_router_layer_keeps_record(tmp_path):
    doc = _pd().guard_doc(_task(tmp_path, fct=fact(flag_reads=3)))
    assert doc["moe_topk_order"]["validated_on"] == "sorted"


NOT_PROOF = {
    "no_fact": None,
    "patched_false": fact(patched=False),
    "not_counting": fact(counting=False),
    "zero_calls": fact(target_calls=0),
    "reads_positive": fact(flag_reads=1),
    "moe_module": fact(moe_modules=["mlp.experts"]),
    "incomplete": fact(incomplete=True),
    "reads_bool": fact(flag_reads=False),
    "calls_bool": fact(target_calls=True),
    "calls_str": fact(target_calls="14"),
    "moe_modules_missing": {"schema": "mk.moe_topk_fact/1", "env": "MK_SORTED_MOE_TOPK=1",
                            "ranks": {"0": {k: v for k, v in RANK.items() if k != "moe_modules"}}},
    "wrong_schema": dict(fact(), schema="mk.moe_topk_fact/0"),
    "wrong_env": dict(fact(), env="MK_SORTED_MOE_TOPK=2"),
    "standin_label": dict(fact(), standin=True),           # MKCA4: a CPU stand-in is never the freeze's proof
    "rank_env_mismatch": fact(env="MK_SORTED_MOE_TOPK=0"),
    "rank_null": {"schema": "mk.moe_topk_fact/1", "env": "MK_SORTED_MOE_TOPK=1", "ranks": {"0": None}},
    "no_ranks": {"schema": "mk.moe_topk_fact/1", "env": "MK_SORTED_MOE_TOPK=1", "ranks": {}},
    "ranks_list": {"schema": "mk.moe_topk_fact/1", "env": "MK_SORTED_MOE_TOPK=1", "ranks": [RANK]},
    "not_a_dict": [fact()],
}


@pytest.mark.parametrize("name", sorted(NOT_PROOF))
def test_no_proof_keeps_record(tmp_path, name):
    doc = _pd().guard_doc(_task(tmp_path, fct=NOT_PROOF[name]))
    assert doc["moe_topk_order"]["validated_on"] == "sorted", name


def test_unreadable_fact_keeps_record(tmp_path):
    assert "moe_topk_order" in _pd().guard_doc(_task(tmp_path, raw="{not json"))


def test_one_rank_short_keeps_record(tmp_path):
    """tp 2, a fact of rank 0 only (or ranks 0 and 5): not every rank proved it."""
    assert "moe_topk_order" in _pd().guard_doc(_task(tmp_path, tp=2, fct=fact(1)))
    f = fact(2)
    f["ranks"]["5"] = f["ranks"].pop("1")
    assert "moe_topk_order" in _pd().guard_doc(_task(tmp_path / "b", tp=2, fct=f))


def test_one_rank_reads_keeps_record(tmp_path):
    f = fact(2)
    f["ranks"]["1"]["flag_reads"] = 2
    assert "moe_topk_order" in _pd().guard_doc(_task(tmp_path, tp=2, fct=f))


def test_no_sorting_env_no_record(tmp_path):
    assert "moe_topk_order" not in _pd().guard_doc(_task(tmp_path, env=None))
    assert "moe_topk_order" not in _pd().guard_doc(_task(tmp_path / "b", env="0"))


# ---- one rule in the author tool and the judge -------------------------------------------------------------------

def test_prepare_direct_rule_is_the_judge_rule(tmp_path):
    import inspect
    pd = _pd()
    for n in ("sorted_topk_env", "moe_topk_proof"):      # mirrored byte for byte
        assert inspect.getsource(getattr(pd, n)) == inspect.getsource(getattr(HC.FG, n)), n
    for n in ("SORTED_TOPK_ENV", "MOE_TOPK_FACT", "MOE_TOPK_FACT_SCHEMA"):
        assert getattr(pd, n) == getattr(HC.FG, n), n
    cases = dict(NOT_PROOF, proof=fact(), proof2=fact(2))
    for i, (name, f) in enumerate(sorted(cases.items())):
        for tp in (1, 2):
            t = _task(tmp_path / f"{i}_{tp}", tp=tp, fct=f)
            meta = json.load(open(os.path.join(t, "meta.json")))
            a, b = pd.moe_topk_proof(t, meta), HC.FG.moe_topk_proof(t, meta)
            assert a[0] is b[0], (name, tp, a, b)
            assert a[0] is (name == "proof" and tp == 1 or name == "proof2" and tp == 2), (name, tp, a)


# ---- the hand-back gate --------------------------------------------------------------------------------------

def _guard(ks, record=True):
    g = {"schema": "mk.guard/1", "framework": {"name": "vllm"}, "tensors": {}}
    if record:
        g["moe_topk_order"] = {"validated_on": "sorted", "env": "MK_SORTED_MOE_TOPK=1", "why": "x"}
    os.makedirs(ks, exist_ok=True)
    json.dump(g, open(os.path.join(ks, "mk_guard.json"), "w"))


def _hb(tmp_path, record):
    hb = tmp_path / "hb"
    if record is not None:
        _guard(str(hb / "kernel_src"), record)
    else:
        os.makedirs(hb / "kernel_src")
    return str(hb)


def test_gate_refuses_missing_record_without_proof(tmp_path):
    t = _task(tmp_path, fct=None)
    meta = json.load(open(os.path.join(t, "meta.json")))
    p = HC.moe_topk_problems(_hb(tmp_path, False), t, meta)
    assert p and "moe_topk_order" in p[0] and "facts/moe_topk.json" in p[0]


@pytest.mark.parametrize("name", ["patched_false", "reads_positive", "moe_module", "zero_calls"])
def test_gate_refuses_missing_record_with_bad_fact(tmp_path, name):
    t = _task(tmp_path, fct=NOT_PROOF[name])
    meta = json.load(open(os.path.join(t, "meta.json")))
    assert HC.moe_topk_problems(_hb(tmp_path, False), t, meta)


def test_gate_refuses_sorting_task_without_guard_file(tmp_path):
    t = _task(tmp_path, fct=None)
    meta = json.load(open(os.path.join(t, "meta.json")))
    assert HC.moe_topk_problems(_hb(tmp_path, None), t, meta)


def test_gate_refuses_a_weakened_record(tmp_path):
    t = _task(tmp_path, fct=None)
    meta = json.load(open(os.path.join(t, "meta.json")))
    hb = _hb(tmp_path, True)
    gp = os.path.join(hb, "kernel_src", "mk_guard.json")
    g = json.load(open(gp))
    g["moe_topk_order"]["validated_on"] = "any"
    json.dump(g, open(gp, "w"))
    assert HC.moe_topk_problems(hb, t, meta)


@pytest.mark.parametrize("change", [{"router_modules": ["os"]}, {"sorted_flags": ["sep"]},
                                    {"env": "MK_SORTED_MOE_TOPK=0"}, {"env": None}])
def test_gate_refuses_a_forged_record(tmp_path, change):
    """MKCA4 review MAJOR-2: the server guard reads router_modules / sorted_flags as DATA, so a record naming any
    module with a truthy attribute reads as 'sorted'; the record must be exactly what guard_doc writes for the task."""
    t = _task(tmp_path, fct=None)
    meta = json.load(open(os.path.join(t, "meta.json")))
    hb = _hb(tmp_path, True)
    gp = os.path.join(hb, "kernel_src", "mk_guard.json")
    g = json.load(open(gp))
    g["moe_topk_order"].update(change)
    json.dump(g, open(gp, "w"))
    assert HC.moe_topk_problems(hb, t, meta)


def test_gate_admits_the_record_guard_doc_writes(tmp_path):
    t = _task(tmp_path, fct=None)
    meta = json.load(open(os.path.join(t, "meta.json")))
    hb = _hb(tmp_path, True)
    gp = os.path.join(hb, "kernel_src", "mk_guard.json")
    g = json.load(open(gp))
    g["moe_topk_order"] = _pd().guard_doc(t)["moe_topk_order"]
    json.dump(g, open(gp, "w"))
    assert HC.moe_topk_problems(hb, t, meta) == []


def test_gate_admits(tmp_path):
    t = _task(tmp_path, fct=fact())
    meta = json.load(open(os.path.join(t, "meta.json")))
    assert HC.moe_topk_problems(_hb(tmp_path / "a", False), t, meta) == []     # proof: no record needed
    assert HC.moe_topk_problems(_hb(tmp_path / "b", True), t, meta) == []      # a kept record: always fine
    t2 = _task(tmp_path / "c", fct=None)
    m2 = json.load(open(os.path.join(t2, "meta.json")))
    assert HC.moe_topk_problems(_hb(tmp_path / "d", True), t2, m2) == []
    t3 = _task(tmp_path / "e", env=None)
    m3 = json.load(open(os.path.join(t3, "meta.json")))
    assert HC.moe_topk_problems(_hb(tmp_path / "f", False), t3, m3) == []      # not sorting: nothing to check


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(HC, "run_model_build", FX.fake_build)
    monkeypatch.setattr(HC, "reference_reader", lambda fw: FX.READER)
    try:
        import contract_finish  # noqa: F401
        has_cf = hasattr(contract_finish, "load_refusals")
    except ImportError:
        has_cf = False
    if not has_cf:
        monkeypatch.setattr(HC, "_load_refusals", FX.load_refusals)
    task = FX.make_task(str(tmp_path))
    mp = os.path.join(task, "meta.json")
    m = json.load(open(mp))
    m["regime"]["env"][ENV] = "1"
    json.dump(m, open(mp, "w"))
    work, sha = FX.make_work(str(tmp_path), task, tree_sha=HC.FG.tree_sha)
    return {"task": task, "work": work, "out": os.path.join(work, "handback"),
            "contract": os.path.join(work, "contract"), "ks": os.path.join(work, "direct", "installed", "kernel_src")}


def _check_with_guard(e, record):
    _guard(e["ks"], record)
    p = os.path.join(e["work"], "verdict", "direct.json")
    d = FX.r(p)
    d["kernel_src_sha"] = HC.FG.tree_sha(e["ks"])
    FX.w(p, d)
    r = PK.pack(e["task"], e["work"], e["out"])
    assert r["ok"], r["problems"]
    return HC.check(e["out"], e["task"], contract=e["contract"], accepting=FX.r(p), accepting_sha=HC._sha(p))


def test_check_runs_the_moe_topk_gate(env):
    c = _check_with_guard(env, False)
    assert any(p.startswith("moe_topk_order:") for p in c["problems"]), c["problems"]


def test_check_with_record_has_no_moe_topk_problem(env):
    c = _check_with_guard(copy.deepcopy(env), True)
    assert not any(p.startswith("moe_topk_order:") for p in c["problems"]), c["problems"]
