"""MKDRAFT3-G2: stage / port phase declarations at Contract (check-refs, judge ref_lib and the architect's
contract_stage copy; fit-params through contract_stage.phase_check), the same semantics as the probe (probe.py).

A fake drafter task (steps 0, 2 draft_extend; 1, 3 draft_decode, facts/steps.json) whose top-k stage exists on the
extend only (its captured boundary ``idx`` is recorded on extend steps only) and whose attention reads the extend's
``seed_out`` or the decode's handed-over ``seed_topk`` (the drafter family's phase-specific ports): with the declarations check-refs passes; without them (the stage list
applied to every step) it fails -- the correct drafter would be refused at Contract while the probe accepts it.
Every misuse fails closed. Fails on 850739c2 (no phase declarations at Contract)."""
import ast
import importlib.util
import inspect
import json
import os
import sys

import pytest
import torch

import ref_lib as RL

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(LA, "skills", "layer-contract", "tools")
PHASE_FNS = ("_phase_tuple", "phase_decl", "stage_applies", "port_applies", "task_phases", "phase_decl_problems",
             "step_phases", "phase_check", "stage_io_plan", "check_stage_io", "phase_scope_problems")
PH = ["draft_extend", "draft_decode", "draft_extend", "draft_decode"]
BOTH = ["draft_extend", "draft_decode"]
FAKE_FAMILY = {"family": "fake_draft", "inputs": {"x": {"role": "stream"}, "seed_topk": {"role": "deferred"}},
               "outputs": [{"name": "out", "compare": {"rule": "decoder_branch"}},
                           {"name": "seed_out", "optional": True, "compare": {"rule": "index_set"}}],
               "state": {"kv_pools": []}}

REF = '''
import torch


def topk_run(S, i):
    b = S.boundary(0, i, "idx")
    yield (0, "seed_out", b["args"][0].double().argsort(-1)[:, -2:].sort(-1).values.double(), b["out"])


def attn_run(S, i):
    yield (0, "y", S.step(0, i)["args"][0].double() * 2, S.step(0, i)["out"])


CHECKS = {CHECKS}


def LAYER(S, i):
    yield (0, "out", S.step(0, i)["args"][0].double() * 2, S.step(0, i)["out"])


def _attn_in(S, i, r):
    x = {{"x": S.step(r, i)["args"][0]}}
    if S.step(r, i)["extra"]["phase"] == "draft_extend" or {IDX_ON_DECODE}:
        x["seed_out"] = S.boundary(r, i, "idx")["out"].double() if S.step(r, i)["extra"]["phase"] == "draft_extend" \\
            else torch.zeros(4, 2, dtype=torch.float64)
    if S.step(r, i)["extra"]["phase"] == "draft_decode":
        x["seed_topk"] = S.step(r, i)["args"][1].double()
    return x


STAGE_IO = {{
    "topk": {{"inputs": lambda S, i, r: {{"x": S.boundary(r, i, "idx")["args"][0]}},
             "ref": lambda S, i, X, r: (X[r]["x"].double().argsort(-1)[:, -2:].sort(-1).values.double(),),
             "native": lambda *a, **k: None{TOPK_IO_PHASES}}},
    "attn": {{"inputs": _attn_in, "ref": lambda S, i, X, r: (X[r]["x"].double() * 2,),
             "native": lambda *a, **k: None}},
}}
'''
CHECKS_OK = '{"c_topk": {"stages": ["topk"], "run": topk_run}, "c_attn": {"stages": ["attn"], "run": attn_run}}'


def make_task(root, steps_json=True, phases=BOTH):
    task = os.path.join(root, "task")
    os.makedirs(os.path.join(task, "reference_io"))
    os.makedirs(os.path.join(task, "facts"))
    g = torch.Generator().manual_seed(0)
    st, rows = [], []
    for i, ph in enumerate(PH):
        x = torch.randn(4, 8, generator=g)
        b = {}
        if ph == "draft_extend":
            b["idx"] = [{"args": [x], "kwargs": {}, "out": x.argsort(-1)[:, -2:].sort(-1).values}]
        seed = torch.arange(8, dtype=torch.int32).repeat(4, 1)
        st.append({"args": [x, seed], "kwargs": {}, "out": x * 2, "extra": {"phase": ph}, "boundaries": b})
        rows.append({"index": i, "case": "c", "phase": ph, "width": 4})
    torch.save({"steps": st, "layer": "fake", "layer_index": 0}, os.path.join(task, "reference_io", "rank0.pt"))
    meta = {"tp": 1, "ut_mode": "dump", "tol": 0.02, "widths": [1], "phases": list(phases),
            "mt": {"schema": "mk.mt/2", "phases": list(phases)},
            "numerics": {"baseline_noise": {"max_rel_err": 0.0}, "negative_controls": {}}}
    json.dump(meta, open(os.path.join(task, "meta.json"), "w"))
    if steps_json:
        json.dump({"schema": "mk.facts/1", "steps": rows}, open(os.path.join(task, "facts", "steps.json"), "w"))
    # MKDRAFT3-LFIX B1: the frozen family the phase declarations are decided against (a drafter: seed_out on the
    # extend, seed_topk on the decode, no KV pool in this fake)
    os.makedirs(os.path.join(task, "run"))
    json.dump(FAKE_FAMILY, open(os.path.join(task, "run", "family.json"), "w"))
    return task


def make_contract(root, *, declare=True, checks=CHECKS_OK, idx_on_decode=False, io_phases=False, edit=None):
    c = os.path.join(root, "contract")
    os.makedirs(c, exist_ok=True)
    open(os.path.join(c, "ref_stages.py"), "w").write(REF.format(
        CHECKS=checks, IDX_ON_DECODE=repr(bool(idx_on_decode)),
        TOPK_IO_PHASES=', "phases": ["draft_extend"]' if io_phases else ""))
    topk = {"id": "topk", "inputs": [{"name": "x"}], "outputs": [{"name": "seed_out"}],
            "numerics": {"seed_out": {"max_abs": 0.0}}}
    attn = {"id": "attn", "inputs": [{"name": "x"}, {"name": "seed_out"}, {"name": "seed_topk"}],
            "outputs": [{"name": "y"}],
            "numerics": {"tol": 0.01}}
    if declare:
        if not io_phases:
            topk["phases"] = ["draft_extend"]
        attn["inputs"][1]["phases"] = ["draft_extend"]
        attn["inputs"][2]["phases"] = ["draft_decode"]
    doc = {"widths": [1], "stages": [topk, attn], "numerics": {"layer_derived": 0.01}}
    if edit:
        edit(doc["stages"])
    json.dump(doc, open(os.path.join(c, "stages.json"), "w"))
    return c


@pytest.fixture(scope="module")
def CS():
    """The architect's method copy (contract_stage.py) as fit-params loads it."""
    if TOOLS not in sys.path:
        sys.path.insert(0, TOOLS)
    import contract_stage
    return contract_stage


def _fresh(tmp_path, **kw):
    RL._SESSIONS.clear()
    task = make_task(str(tmp_path), **{k: kw.pop(k) for k in ("steps_json", "phases") if k in kw})
    return task, make_contract(str(tmp_path), **kw)


def test_correct_drafter_contract_passes_check_refs(tmp_path):
    task, c = _fresh(tmp_path)
    r = RL.check_refs(task, c)
    assert r["ok"], r["problems"]
    assert r["checks"]["c_topk"]["cases"] == 2 and r["checks"]["c_attn"]["cases"] == 4      # extend steps only
    assert r["stage_io"]["stages"]["topk"]["ok"] and r["stage_io"]["stages"]["attn"]["ok"]


def test_same_contract_without_declarations_is_refused(tmp_path):
    # the stage list applied to every captured step (unchanged rule): the top-k check / STAGE_IO fail on decode steps
    task, c = _fresh(tmp_path, declare=False)
    r = RL.check_refs(task, c)
    assert not r["ok"]
    assert not r["checks"]["c_topk"]["ok"] and "step 1" in r["checks"]["c_topk"]["errors"][0]


def test_stage_io_declaration_counts_as_stage_phases(tmp_path):
    task, c = _fresh(tmp_path, io_phases=True)
    r = RL.check_refs(task, c)
    assert r["ok"], r["problems"]


@pytest.mark.parametrize("kw,word", [
    ({"idx_on_decode": True}, "inputs ['seed_out'] given on a draft_decode step, where their ports do not apply"),
    ({"checks": '{"c": {"stages": ["topk", "attn"], "run": topk_run, "numerics": {"max_abs": 0.0}}}'},
     "apply to different phases"),
    ({"edit": lambda st: st[0].__setitem__("phases", ["decode"])}, "not a phase of the task"),
    ({"edit": lambda st: st[1]["inputs"][2].__setitem__("phases", ["target_verify"])}, "not a phase of the task"),
    ({"edit": lambda st: (st[1].__setitem__("phases", ["draft_extend"]),)}, "outside its stage's"),
    ({"steps_json": False}, "no facts/steps.json phase"),
])
def test_misuse_fails_closed(tmp_path, kw, word):
    task, c = _fresh(tmp_path, **kw)
    r = RL.check_refs(task, c)
    assert not r["ok"]
    text = json.dumps(r["problems"]) + json.dumps({k: v.get("errors") for k, v in r["checks"].items()})
    assert word in text, text[:2000]


def test_check_returning_a_non_applying_output_fails(tmp_path):
    # an output port declared for draft_extend only (attn's own seed_out: a family port that does not exist on the
    # decode), returned by its check on a draft_decode step: an error, not silently compared nor dropped
    def edit(st):
        st[1]["outputs"].append({"name": "seed_out", "phases": ["draft_extend"]})
    checks = ('{"c_topk": {"stages": ["topk"], "run": topk_run}, "c_attn": {"stages": ["attn"], "run": lambda S, i: '
              'list(attn_run(S, i)) + [(0, "seed_out", S.step(0, i)["args"][0].double(), S.step(0, i)["args"][0])]}}')
    task, c = _fresh(tmp_path, edit=edit, checks=checks)
    r = RL.check_refs(task, c)
    assert not r["ok"] and not r["checks"]["c_attn"]["ok"]
    assert any("returned on a draft_decode step, where its port does not apply" in e
               for e in r["checks"]["c_attn"]["errors"]), r["checks"]["c_attn"]["errors"]


@pytest.mark.parametrize("edit,word", [
    # MKDRAFT3-LFIX B1: declarations that would hide work are refused at Contract too (check-refs and fit-params)
    (lambda st: st[1]["outputs"][0].__setitem__("phases", ["draft_decode"]), "attn port y is declared"),
    (lambda st: st[1]["inputs"][1].pop("phases"), "attn reads seed_out from topk.seed_out, but stage topk is declared"),
])
def test_hiding_declarations_refused_at_contract(tmp_path, CS, edit, word):
    task, c = _fresh(tmp_path, edit=edit)
    r = RL.check_refs(task, c)
    assert not r["ok"] and any(word in p for p in r["problems"]), r["problems"]
    RL._SESSIONS.clear()
    assert any(word in p for p in CS.cmd_check_refs(task, c, write=False)["problems"])
    S = CS.Session(task)
    stages, mod = CS.load_contract(c)
    fn, steps, why = CS.phase_check(S, stages, mod.STAGE_IO, ["topk"], mod.CHECKS["c_topk"]["run"], [0, 1, 2, 3])
    assert steps == [] and why and word in why                      # fit-params: the check does not run


def test_phase_declarations_on_a_target_task_refused(tmp_path, CS):
    # MKDRAFT3-LFIX B1 (a): a phases key on a task that is not a drafter task is refused, never honoured
    task, c = _fresh(tmp_path)
    mp = os.path.join(task, "meta.json")
    m = json.load(open(mp))
    m["mt"] = {"schema": "mk.mt/1", "phases": BOTH}
    json.dump(m, open(mp, "w"))
    RL._SESSIONS.clear()
    r = RL.check_refs(task, c)
    assert not r["ok"] and any("accepted on a drafter task only" in p for p in r["problems"]), r["problems"]
    S = CS.Session(task)
    stages, mod = CS.load_contract(c)
    fn, steps, why = CS.phase_check(S, stages, mod.STAGE_IO, ["topk"], mod.CHECKS["c_topk"]["run"], [0, 1, 2, 3])
    assert steps == [] and "accepted on a drafter task only" in why
    assert "accepted on a drafter task only" in RL.phase_decl_problems(stages, mod.STAGE_IO, BOTH, task)[0]


def test_method_copy_check_refs_agrees(tmp_path, CS):
    task, c = _fresh(tmp_path)
    r = CS.cmd_check_refs(task, c, write=False)
    assert r["ok"], r["problems"]
    RL._SESSIONS.clear()
    task2, c2 = _fresh(tmp_path / "nodecl", declare=False)
    assert not CS.cmd_check_refs(task2, c2, write=False)["ok"]


def test_fit_params_phase_check_is_check_refs_rule(tmp_path, CS):
    task, c = _fresh(tmp_path)
    S = CS.Session(task)
    stages, mod = CS.load_contract(c)
    run = mod.CHECKS["c_topk"]["run"]
    fn, steps, why = CS.phase_check(S, stages, mod.STAGE_IO, ["topk"], run, [0, 1, 2, 3])
    assert why is None and steps == [0, 2]
    nd = {"stages": [dict(s, phases=None) if False else {k: v for k, v in s.items() if k != "phases"}
                     for s in stages["stages"]]}
    for s_ in nd["stages"]:
        s_["inputs"] = [{k: v for k, v in p.items() if k != "phases"} for p in s_["inputs"]]
    fn2, steps2, why2 = CS.phase_check(S, nd, {}, ["topk"], run, [0, 1, 2, 3])
    assert fn2 is run and steps2 == [0, 1, 2, 3] and why2 is None          # no declaration: the same objects


def test_phase_functions_identical_in_judge_and_method_copy():
    tools = ast.parse(open(os.path.join(TOOLS, "contract_stage.py")).read())
    tdefs = {n.name: ast.unparse(n) for n in tools.body if isinstance(n, ast.FunctionDef)}
    for name in PHASE_FNS:
        assert ast.unparse(ast.parse(inspect.getsource(getattr(RL, name))).body[0]) == tdefs[name], name


def test_probe_and_contract_refuse_the_same_declarations(tmp_path):
    # the probe's contract_phase_problems (judge/probe.py) and ref_lib's phase_decl_problems: same texts
    import direct_fakes as F
    cases = [lambda st: None, lambda st: st[0].__setitem__("phases", ["decode"]),
             lambda st: st[0].__setitem__("phases", []),
             lambda st: st[1]["inputs"][2].__setitem__("phases", ["target_verify"]),
             lambda st: st[1].__setitem__("phases", ["draft_extend"]),
             lambda st: (st[0].__setitem__("phases", ["draft_extend"]), st[1].__setitem__("phases", ["draft_extend"]),
                         [p.pop("phases", None) for p in st[1]["inputs"]])]
    with F.judge_modules() as (_, pb):
        task = make_task(str(tmp_path / "t"))
        for k, edit in enumerate(cases):
            c = make_contract(str(tmp_path / f"c{k}"), edit=edit)
            doc = json.load(open(os.path.join(c, "stages.json")))
            want = RL.phase_decl_problems(doc, {}, BOTH, task)
            # the probe's Contract over the same stages.json (its STAGE_IO from the stub loader: the same file)
            got = pb.contract_phase_problems(pb.Contract(c), BOTH, task)
            assert got == want, (k, got, want)
            assert bool(want) == (k > 0)
