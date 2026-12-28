"""MKDRAFT-4 (DRAFTER_DESIGN 5 / 7): the hand-back of a DRAFTER task (draft_extend / draft_decode, mk.mt/2) --
handback_lib's draft case model (== the KUT judge's mt_cases @f2ca1580), support.json cases / phases / default-deny
refusals (each fallback native), the declaration checks, and the GPU legs: computed for the draft phases with the
verify legs' rule, then REFUSED (never passed) because no draft variant task / drafter harness exists in this judge
revision. Target tasks keep every record they had (the verify task's "draft / draft_extend steps" refusal included)."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))
TOOLS = os.path.join(os.path.dirname(HERE), "skills", "layer-optimize", "tools")
sys.path.insert(0, TOOLS)

import hb_fixture as FX  # noqa: E402
import handback_check as HC  # noqa: E402
import pack_handback as PK  # noqa: E402

UM = HC.UM
Q, CHAIN = 3, 2
DRAFT = {"algorithm": "EAGLE", "q_per_req": Q, "chain": CHAIN, "topk": 1, "ragged": "static", "num_reqs": [1, 2],
         "accept_patterns": ["all", "one"], "seed": {"reuse": True, "width": 2048}}
DPH = ["draft_extend", "draft_decode"]


def draft_meta(phases=DPH, draft=None, **kw):
    m = {"widths": [], "context_buckets": [1024, 2048],
         "mt": {"schema": "mk.mt/2", "phases": list(phases), "draft": dict(draft or DRAFT)}}
    m["widths"] = sorted({e["T"] for e in UM.deploy_grid(m)})
    m.update(kw)
    return m


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(HC, "run_model_build", FX.fake_build)   # MKHAND1: no framework here
    monkeypatch.setattr(HC, "reference_reader", lambda fw: FX.READER)   # MKHAND1: the toy reader
    try:
        import contract_finish
        has_cf = hasattr(contract_finish, "load_refusals")
    except ImportError:
        has_cf = False
    if not has_cf:
        monkeypatch.setattr(HC, "_load_refusals", FX.load_refusals)
    task = FX.make_task(str(tmp_path))
    work, sha = FX.make_work(str(tmp_path), task, tree_sha=HC.FG.tree_sha)
    return {"task": task, "work": work, "sha": sha, "out": os.path.join(work, "handback"),
            "contract": os.path.join(work, "contract"), "d": str(tmp_path)}


def _integrity(task):
    import importlib.util
    spec = importlib.util.spec_from_file_location("hbd_integrity", os.path.join(task, "mk_ut", "integrity.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_draft(e, phases=DPH, contract_widths=None, facts=True, pack=True):
    """hb_fixture's decode task turned into a declared DRAFTER task (meta.mt mk.mt/2, cases.json draft cases,
    facts/draft.json, run/ut_result phases / cases, re-pinned); then the handback is packed."""
    task = e["task"]
    meta = FX.r(os.path.join(task, "meta.json"))
    dm = draft_meta(phases)
    meta.update(mt=dm["mt"], phases=list(phases), widths=dm["widths"])
    os.remove(os.path.join(task, "meta.json"))
    FX.w(os.path.join(task, "meta.json"), meta)
    man = FX.manifest([1], [1024])
    man["layer_cases"] = [UM.make_case(g["phase"], g["R"], g["Q"], g["ctx_list"], steps=7, seeds=[100 + i])
                          for i, g in enumerate(UM.deploy_grid(meta))]
    man["sequence"]["from"] = man["layer_cases"][0]["sig"]
    man["workload"]["weights"] = {c["sig"]: 0.1 for c in man["layer_cases"]}
    os.remove(os.path.join(task, "cases.json"))
    FX.w(os.path.join(task, "cases.json"), man)
    if facts:
        FX.w(os.path.join(task, "facts", "draft.json"), {"schema": "mk.facts.draft/1", "seed": DRAFT["seed"]})
    ut = FX.r(os.path.join(task, "run", "ut_result.json"))
    ut.update(phases=UM.phases_of(meta), cases=UM.support_cases(meta))
    FX.w(os.path.join(task, "run", "ut_result.json"), ut)
    sj = FX.r(os.path.join(e["contract"], "stages.json"))
    sj["widths"] = list(contract_widths if contract_widths is not None else meta["widths"])
    FX.w(os.path.join(e["contract"], "stages.json"), sj)
    _integrity(task).pin(task, ["cases.json", "layer_hooks.py", "facts", "mk_ut", "unittest.py"])
    # MKCTX1: a drafter phase keeps its bucket label as max_context (its harness judges other steps than the eager
    # leg's), so the toy adapter claims the label 2048, not the decode fixture's judged 2050
    ks = os.path.join(e["work"], "direct", "installed", "kernel_src")
    FX.kernel_src(ks, adapter=FX.ADAPTER.replace('"max_context": 2050', '"max_context": 2048'))
    dv = os.path.join(e["work"], "verdict", "direct.json")
    FX.w(dv, dict(FX.r(dv), kernel_src_sha=HC.FG.tree_sha(ks)))
    if pack:
        r = PK.pack(task, e["work"], e["out"])
        assert r["ok"], r["problems"]
    return meta


def _check(e, **kw):
    p = os.path.join(e["work"], "verdict", "direct.json")
    return HC.check(e["out"], e["task"], contract=e["contract"], accepting=FX.r(p), accepting_sha=HC._sha(p), **kw)


# ---------------------------------------------------------------------------------------------------------------
# handback_lib: the draft case model == the KUT judge's
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("meta", [
    draft_meta(), draft_meta(["draft_decode"]), draft_meta(["draft_extend"]),
    draft_meta(draft=dict(DRAFT, cases=[[1, 1024], [2, 2048]], num_reqs=[1, 2])),
    draft_meta(draft=dict(DRAFT, ctx_mix=[[1024, 2048]], context_buckets=[4096])),
])
def test_lib_draft_model_equals_kut(meta):
    MT = HC._kut("mt_cases")
    assert UM.deploy_grid(meta) == MT.deploy_grid(meta)
    assert UM.support_cases(meta) == MT.support_cases(meta)
    assert UM.is_draft_meta(meta) is True is MT.is_draft_meta(meta)
    for e in UM.deploy_grid(meta):
        c = UM.make_case(e["phase"], e["R"], e["Q"], e["ctx_list"], steps=3, seeds=[1])
        assert c == MT.make_case(e["phase"], e["R"], e["Q"], e["ctx_list"], steps=3, seeds=[1])
        assert MT.case_problems(c) == []
    assert MT.meta_problems(meta) == []


def test_lib_target_metas_unchanged():
    for meta in ({"widths": [1, 2], "context_buckets": [1024]},
                 {"widths": [3, 6], "context_buckets": [1024], "mt": {"schema": "mk.mt/1", "phases": ["target_verify"],
                                                                       "verify": {"q_per_req": 3, "num_reqs": [1, 2]}}}):
        assert UM.is_draft_meta(meta) is False
        assert UM.support_cases(meta) == HC._kut("mt_cases").support_cases(meta)
    with pytest.raises(UM.CaseError):
        UM.sig_for("draft_extend", 1, 1, [1024])
    with pytest.raises(UM.CaseError):
        UM.sig_for("draft_decode", 1, 2, [1024])


# ---------------------------------------------------------------------------------------------------------------
# refusals (DRAFTER_DESIGN 7), support.json, declaration
# ---------------------------------------------------------------------------------------------------------------

DESIGN7 = ("decode / target_verify steps", "prefill / extend / mixed / idle steps of the draft model",
           "LM head, shared_head.norm", "sampling / top-1 proposal selection / rejection sampling",
           "embedding lookup", "tree drafts (speculative topk > 1)", "draft_extend q_per_req not in [3]",
           "draft_extend width not in [3, 6] at q_per_req 3", "draft_decode width not in [1, 2]",
           f"draft chain != {CHAIN}", "seed width != 2048", "draft_decode without seed reuse",
           "speculative token map", "draft algorithm other than EAGLE (EAGLE3, DSpark / DFlash block drafts, "
           "standalone, ngram)", "multiple MTP layers", "pipeline parallel (pp > 1) / DP attention",
           "a draft attention backend other than the frozen one", "first draft call under graph capture",
           "tp != 2", "context > 2048", "expert parallel (ep > 1)")


def _cases(meta):
    return UM.support_cases(meta)


def test_drafter_refusals_default_deny_each_native():
    meta = draft_meta()
    rs = HC.freeze_refusals(DPH, meta["widths"], 2048, 2, {"name": "sglang", "version": "x"}, cases=_cases(meta),
                            draft=meta["mt"]["draft"])
    whats = [r["what"] for r in rs]
    for need in DESIGN7:
        assert any(w.startswith(need) for w in whats), need
    assert all(r["fallback"] == "native" for r in rs)
    assert not any(w == "prefill / extend" or w.startswith("target_verify") for w in whats)
    nr = HC.freeze_refusals(DPH, meta["widths"], 2048, 2, None, cases=_cases(meta),
                            draft=dict(DRAFT, seed={"reuse": False, "width": None}))
    assert "draft_decode with seed reuse" in [r["what"] for r in nr]


def test_target_refusals_unchanged():
    vc = [{"phase": "decode", "width": 1, "q_per_req": 1}, {"phase": "target_verify", "width": 6, "q_per_req": 3}]
    a = HC.freeze_refusals(["decode", "target_verify"], [1, 6], 2048, 2, None, cases=vc)
    b = HC.freeze_refusals(["decode", "target_verify"], [1, 6], 2048, 2, None, cases=vc, draft=DRAFT)
    assert a == b
    assert "draft / draft_extend steps (MTP / DSpark draft layers)" in [r["what"] for r in a]
    assert not any("first draft call" in r["what"] for r in a)


def test_drafter_support_and_cpu_check(env):
    meta = make_draft(env)
    sup = FX.r(os.path.join(env["out"], "support.json"))
    assert sup["phases"] == DPH and sup["cases"] == UM.support_cases(meta)
    for need in DESIGN7:
        assert any(w.startswith(need) for w in sup["refusals"]), need
    c = _check(env)
    assert c["ok"], c["problems"]


def test_drafter_gpu_legs_never_passed(env):
    """MKDRAFT3-hb: the draft legs are built as variants now (tests/test_handback_draft_legs.py); this toy drafter's
    facts/draft.json is not a complete capture, so every variant is inadmissible: a problem, nothing runs."""
    make_draft(env)
    seen = []
    c = _check(env, gpu=True, work=os.path.join(env["d"], "gpu"))
    assert not c["ok"]
    assert c["gpu"]["problems"] and all("draft" in p for p in c["gpu"]["problems"])
    assert any("is not an admissible drafter task" in p for p in c["problems"])
    meta = FX.r(os.path.join(env["task"], "meta.json"))
    support = FX.r(os.path.join(env["out"], "support.json"))
    r = HC.gpu_check(env["out"], env["task"], meta, support, os.path.join(env["d"], "g2"),
                     run=lambda d, log: seen.append(d) or {"correctness": "PASS"},
                     gate=lambda d, out: seen.append(d) or {"ok": True})
    assert r["problems"] and seen == [] and not os.path.exists(os.path.join(env["d"], "g2", "fallback"))
    assert not os.path.exists(os.path.join(env["d"], "g2", "fallback_num_reqs", "gate.json"))
    assert r["fallback"]["draft"] and r["boundary"]["draft"]


def test_gpu_draft_cases():
    meta = draft_meta(draft=dict(DRAFT, num_reqs=[1, 2, 4]))
    s = {"phases": DPH, "cases": UM.support_cases(meta), "max_context": 2048}
    fb, bd = HC.gpu_draft_cases(meta, s)
    assert fb == [("draft_extend", 1, Q + 1, 1024), ("draft_extend", 1, Q + 1, 2048),
                  ("draft_extend", 5, Q, 1024), ("draft_extend", 5, Q, 2048),
                  ("draft_decode", 5, 1, 1024), ("draft_decode", 5, 1, 2048)]
    assert bd == [("draft_extend", 1, Q, 1024), ("draft_extend", 1, Q, 2048), ("draft_extend", 4, Q, 1024),
                  ("draft_extend", 4, Q, 2048), ("draft_decode", 1, 1, 1024), ("draft_decode", 1, 1, 2048),
                  ("draft_decode", 4, 1, 1024), ("draft_decode", 4, 1, 2048)]
    # a frozen R the contract dropped is the fallback's R; every fallback case is outside support.json
    s2 = dict(s, cases=[c for c in s["cases"] if c["width"] // c["q_per_req"] != 2])
    fb2, bd2 = HC.gpu_draft_cases(meta, s2)
    assert [c[1] for c in fb2 if c[2] == Q or c[0] == "draft_decode"] == [2, 2, 2, 2]
    sup = HC.support_triples(s2)
    assert all((p, r * q, q) not in sup for p, r, q, _ in fb2)
    assert all((p, r * q, q) in sup for p, r, q, _ in bd2)
    assert HC.gpu_draft_cases({"widths": [1]}, {"phases": ["decode"], "widths": [1], "max_context": 1024}) == ([], [])


def test_contract_narrowing_refuses_a_lost_draft_phase(env):
    make_draft(env, contract_widths=[1, 2], pack=False)
    meta = FX.r(os.path.join(env["task"], "meta.json"))
    sup, full = HC.support_of(env["task"], meta, env["contract"], [])
    assert sup["phases"] == ["draft_decode"]
    assert [c["phase"] for c in sup["cases"]] == ["draft_decode", "draft_decode"]
    lost = [r for r in full if r["what"] == "draft_extend"]
    assert lost and lost[0]["fallback"] == "native" and lost[0]["source"] == "contract"


@pytest.mark.parametrize("support,needle", [
    ({"phases": DPH}, "a drafter support.json needs its cases"),
    ({"phases": DPH, "cases": [{"phase": "draft_extend", "width": 3, "q_per_req": 1}]}, "is not {phase draft_extend"),
    ({"phases": DPH, "cases": [{"phase": "draft_decode", "width": 4, "q_per_req": 2}]}, "is not {phase draft_extend"),
    ({"phases": DPH, "cases": [{"phase": "draft_decode", "width": 2, "q_per_req": 1},
                               {"phase": "decode", "width": 2, "q_per_req": 1}]}, "is not {phase draft_extend"),
    ({"phases": ["draft_decode", "decode"], "cases": [{"phase": "draft_decode", "width": 2, "q_per_req": 1}]},
     "phase 'decode' in a drafter support.json"),
    ({"phases": DPH, "cases": [{"phase": "draft_decode", "width": 2, "q_per_req": 1}]},
     "the phases of cases ['draft_decode'] are not phases"),
    ({"phases": DPH, "cases": [{"phase": "draft_decode", "width": 2, "q_per_req": 1}] * 2}, "listed twice"),
])
def test_drafter_cases_schema(support, needle):
    p = HC.cases_schema_problems(support)
    assert any(needle in x for x in p), p


def test_drafter_cases_schema_ok_and_target_unchanged():
    meta = draft_meta()
    assert HC.cases_schema_problems({"phases": DPH, "cases": UM.support_cases(meta)}) == []
    assert HC.cases_schema_problems({"phases": ["decode"]}) == []
    bad = {"phases": ["decode", "target_verify"], "cases": [{"phase": "decode", "width": 1, "q_per_req": 1}]}
    assert HC.cases_schema_problems(bad) == ["support.json: cases without a target_verify case (a decode-only "
                                             "handback has no cases key)"]


def test_drafter_declaration(env):
    make_draft(env, facts=False, pack=False)
    meta = FX.r(os.path.join(env["task"], "meta.json"))
    p = HC.phase_problems(env["task"], meta, "w")
    assert p == ["w: a drafter task without facts/draft.json"]
    bad = json.loads(json.dumps(meta))
    bad["mt"]["phases"] = ["draft_extend", "decode"]
    p = HC.phase_problems(env["task"], bad, "w")
    assert any("the drafter is a separate task" in x for x in p), p
    bad = json.loads(json.dumps(meta))
    bad["mt"]["draft"]["topk"] = 2
    assert any("topk 2" in x for x in HC.phase_problems(env["task"], bad, "w"))
    man = FX.r(os.path.join(env["task"], "cases.json"))
    man["layer_cases"][0]["regime"] = "decode"
    os.remove(os.path.join(env["task"], "cases.json"))
    FX.w(os.path.join(env["task"], "cases.json"), man)
    assert any("regime 'decode', not one of the task's phases" in x for x in HC.phase_problems(env["task"], meta, "w"))


def test_drafter_pack_refused_without_facts(env):
    make_draft(env, facts=False, pack=False)
    r = PK.pack(env["task"], env["work"], env["out"])
    assert not r["ok"] and any("facts/draft.json" in p for p in r["problems"])


def test_contract_widths_never_keep_an_ambiguous_draft_width():
    """MKDRAFT2 review m3: a contract that narrows by ``widths`` only cannot say which phase a width shared by
    draft_extend (R x Q) and draft_decode (R) keeps: both are dropped (native), never kept for the wrong phase."""
    meta = draft_meta(draft=dict(DRAFT, num_reqs=[1, 3]))                 # extend 3 (R 1), 9; decode 1, 3 (R 3)
    keys = {(c["phase"], c["width"]) for c in HC.support_cases(meta, {"widths": [1, 3, 9]}, [1, 3, 9])}
    assert keys == {("draft_extend", 9), ("draft_decode", 1)}
    sj = {"cases": [{"phase": "draft_decode", "width": 3, "q_per_req": 1}]}   # explicit cases: no ambiguity
    assert {(c["phase"], c["width"]) for c in HC.support_cases(meta, sj, [1, 3, 9])} == {("draft_decode", 3)}
    tmeta = {"widths": [1, 4], "context_buckets": [1024],                    # a target task: unchanged
             "mt": {"schema": "mk.mt/1", "phases": ["decode", "target_verify"],
                    "verify": {"q_per_req": 4, "num_reqs": [1], "algorithm": "mtp", "topk": 1, "ragged": "static"}}}
    assert HC.support_cases(tmeta, {"widths": [4]}, [4]) == [c for c in UM.support_cases(tmeta)
                                                              if c["phase"] != "decode" or c["width"] == 4]
