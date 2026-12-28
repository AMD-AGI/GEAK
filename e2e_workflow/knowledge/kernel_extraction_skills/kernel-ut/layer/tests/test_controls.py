"""CPU tests of judge/controls.py, judge/controls_rt.py and tools/plan_controls.py (judge_specs.md 6)."""
import ast
import importlib.util
import json
import math
import os
import shutil
import sys
import types

import pytest

sys.dont_write_bytecode = True
LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")
FIX = os.path.join(LAYER, "tests", "fixtures", "controls")
CONST = json.load(open(os.path.join(JUDGE, "CONSTANTS.json")))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


CT = _load("_t_controls", os.path.join(JUDGE, "controls.py"))
RT = _load("_t_controls_rt", os.path.join(JUDGE, "controls_rt.py"))


def _plan_tool():
    return _load("_t_plan_controls", os.path.join(LAYER, "tools", "plan_controls.py"))


class Rep:
    def __init__(self):
        self.errors, self.warnings, self.info = [], [], {}

    def err(self, m):
        self.errors.append(m)

    def warn(self, m):
        self.warnings.append(m)


def _fix(task, name):
    with open(os.path.join(FIX, task, name)) as fh:
        return json.load(fh)


def case(sig, correct=True, err=0.0, **kw):
    return dict(case=sig, correct=correct, max_rel_err=err, **kw)


def report(tp=2, **secs):
    """{rank<i>: {section: [cases]}}; ``secs[s]`` is a list (every rank) or {rank: list}."""
    out = {}
    for r in range(tp):
        rk = f"rank{r}"
        out[rk] = {}
        for s in CT.VALUE_SECTIONS:
            v = secs.get(s, [case(f"{s}_w1_ctx1024")])
            out[rk][s] = [dict(c) for c in (v.get(rk, [case(f"{s}_ok")]) if isinstance(v, dict) else v)]
    return out


def failing_everywhere(err=0.5):
    return report(**{s: [case(f"{s}_w1", False, err), case(f"{s}_w4", False, err * 2)] for s in CT.VALUE_SECTIONS})


# ---------------------------------------------------------------------------------------------------------------
# judge_specs 6 tests
# ---------------------------------------------------------------------------------------------------------------

def test_generic_controls_table(old_tree):
    assert CT.CONTROLS == {
        "noop": (True, (), None), "within_tol": (True, (), None),
        "scale_out": (False, ("eager", "random", "sequence", "graph_replay"), None),
        "rank_skew": (False, ("eager", "random"), "last"),
        "stale_output": (False, ("random",), None), "skip_kv_write": (False, ("sequence",), None)}
    assert CT.VALUE_SECTIONS == ("eager", "random", "graph_replay", "sequence")
    src = open(os.path.join(old_tree, "kernel_workflow/layer/scripts/verify_freeze.py")).read()
    tree = ast.parse(src)
    old = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and \
                n.targets[0].id in ("CONTROLS", "VALUE_SECTIONS", "NO_EFFECT", "_NOT_RUN_NOTES"):
            old[n.targets[0].id] = ast.literal_eval(n.value)
    assert old["CONTROLS"] == CT.CONTROLS and old["VALUE_SECTIONS"] == CT.VALUE_SECTIONS
    assert old["NO_EFFECT"] == CT.NO_EFFECT and old["_NOT_RUN_NOTES"] == CT._NOT_RUN_NOTES
    # the generic template family covers exactly the table
    assert set(RT.GENERIC_BASES) == set(CT.CONTROLS)


def test_control_rule_must_pass():
    rep = report()
    for name in ("noop", "within_tol"):
        good, s = CT.eval_control(name, True, None, rep, 2, True)
        assert good and s["why"] == ""
        good, s = CT.eval_control(name, False, None, failing_everywhere(), 2, True)
        assert not good and s["why"] == "a correct candidate was rejected"
        good, s = CT.eval_control(name, True, "rank1 timed out", rep, 2, True)
        assert not good and s["why"].startswith("leg incomplete")


def test_passing_wrong_control_fails():
    for name in ("scale_out", "rank_skew", "stale_output", "skip_kv_write", "skip_kv_write@pool_a"):
        good, s = CT.eval_control(name, True, None, failing_everywhere(), 2, True)
        assert not good and "a wrong candidate PASSED" in s["why"]
    good, s = CT.eval_task_control("scale_input_layernorm", {"checks": ["eager"], "bug": "x"}, True, None,
                                   failing_everywhere(), False)
    assert not good and "a wrong candidate PASSED" in s["why"]
    # a wrong control that changed nothing is NO_EFFECT
    good, s = CT.eval_task_control("hollow", {"checks": ["eager"], "bug": "x"}, False, None, report(), False)
    assert not good and s["why"] == CT.NO_EFFECT


def test_failure_not_seen_by_section():
    only_eager = report(eager=[case("e", False, 0.3)])
    good, s = CT.eval_control("scale_out", False, None, only_eager, 2, True)
    assert not good and s["why"] == "failure not seen by ['random', 'sequence', 'graph_replay'] (the check that can see it)"
    good, s = CT.eval_control("scale_out", False, None, only_eager, 2, False)
    assert not good and "['random', 'sequence']" in s["why"]
    # rank_skew must be seen on the LAST rank
    r0_only = report(eager={"rank0": [case("e", False, 0.3)]}, random={"rank0": [case("r", False, 0.3)]})
    good, s = CT.eval_control("rank_skew", False, None, r0_only, 2, True)
    assert not good and "['eager', 'random']" in s["why"]
    r1 = report(eager={"rank1": [case("e", False, 0.3)]}, random={"rank1": [case("r", False, 0.3)]})
    assert CT.eval_control("rank_skew", False, None, r1, 2, True)[0]
    # skip_kv_write@pool: skip_kv_write's rule (sequence)
    seq = report(sequence=[case("seq", False, 0.2)])
    assert CT.eval_control("skip_kv_write@model.layers.2.self_attn.indexer.k_cache", False, None, seq, 2, True)[0]
    assert not CT.eval_control("skip_kv_write", False, None, only_eager, 2, True)[0]
    # task control: every declared check
    good, s = CT.eval_task_control("c", {"checks": ["eager", "sequence"]}, False, None, only_eager)
    assert not good and s["why"] == "failure not seen by ['sequence'] (the checks controls.json names)"
    good, s = CT.eval_task_control("c", {"checks": ["eager", "sequence"]}, False, None, only_eager, any_check=True)
    assert good and s["min_failing_err"] == 0.3


def test_capture_failure_never_counts():
    cap = report(graph_replay=[case("gr", False, math.inf, note="capture failed on at least one rank")],
                 random=[case("r", False, None, note="value-parity raised: RuntimeError")])
    good, s = CT.eval_task_control("c", {"checks": ["graph_replay", "random"]}, False, None, cap)
    assert not good and s["why"].startswith(CT.NO_EFFECT) and "graph capture failures" in s["why"]
    # a value case without a finite error (a swallowed exception) does not count either
    nan = report(sequence=[case("s", False, float("nan"))])
    assert not CT.eval_task_control("c", {"checks": ["sequence"]}, False, None, nan)[0]
    # an exact KV-write mismatch is positive evidence (GLM-I14)
    kvw = report(sequence=[case("kv_write[0]:w1_ctx1024", False, None, kv_code_frac=0.5)])
    good, s = CT.eval_task_control("skip_index_k_write", {"checks": ["sequence"]}, False, None, kvw)
    assert good, s["why"]
    # ... but not when its note says it did not run
    kvx = report(sequence=[case("kv_write[0]:w1", False, None, kv_code_frac=0.5, note="graph_replay_raised: x")])
    assert not CT.eval_task_control("c", {"checks": ["sequence"]}, False, None, kvx)[0]


def test_below_tol_refused_for_family_control(tmp_path):
    ran = report(eager=[case("e", True, 0.001)])
    spec = {"below_tol": "the bug is 1e-3 relative, below tol 0.02", "bug": "x"}
    good, s = CT.eval_task_control("small", spec, True, None, ran)
    assert good and s["why"].startswith("(below_tol")
    good, s = CT.eval_task_control("small", spec, True, None, ran, required=True)
    assert not good and "below_tol is not allowed" in s["why"]
    good, s = CT.eval_task_control("small", dict(spec, category="norm"), True, None, ran)
    assert not good and "below_tol is not allowed" in s["why"]
    # static S15: a below_tol control cannot carry a category
    task = _mk_task(tmp_path, {"small": dict(spec, category="norm")})
    rep = Rep()
    CT.check_task_controls(task, {"candidate_bind": {"impl_module": "mk_adapter"}}, rep, True)
    assert any("below_tol control cannot stand for category" in e for e in rep.errors)


class _FakeFamily(types.ModuleType):
    """Stub of judge/family.py's eval_expr (another work package): ``iface.<path> <op> <int>``."""

    def eval_expr(self, expr, env):
        lhs, op, rhs = expr.split()
        v = env
        for p in lhs.split("."):
            v = v[p]
        return {">": v > int(rhs), "==": v == int(rhs)}[op]


def test_category_required_when_expr(monkeypatch):
    monkeypatch.setitem(sys.modules, "_mk_judge_family", _FakeFamily("_mk_judge_family"))
    fam = {"negative_controls": {"required_categories": [
        {"category": "tp_allreduce", "when": "iface.tp > 1"}, "norm",
        {"category": "index_k_write", "record_only": True, "_src": "S-5"},
        {"category": "kv_write@model.layers.1.idx"}]}}
    specs = _fix("vllm_dense", "controls.json")
    ok = {n: {"verdict": "ok"} for n in specs}
    gen = {"skip_kv_write@model.layers.1.idx": {"verdict": "ok"}}
    assert CT.category_problems(fam, {"tp": 2}, ok, specs, gen) == []
    bad = dict(ok, skip_all_reduce={"verdict": "FAIL", "why": "NO_EFFECT"})
    probs = CT.category_problems(fam, {"tp": 2}, bad, specs, gen)
    assert len(probs) == 1 and probs[0].startswith("category tp_allreduce: no caught control")
    assert CT.category_problems(fam, {"tp": 1}, bad, specs, gen) == []        # when does not hold
    probs = CT.category_problems(fam, {"tp": 1}, ok, specs, {"skip_kv_write@model.layers.1.idx": {"verdict": "FAIL"}})
    assert probs and probs[0].startswith("category kv_write@model.layers.1.idx")
    # an explicit category key in controls.json; below_tol never counts
    specs2 = {"my_gate": {"checks": ["sequence"], "category": "output_gate"}}
    fam2 = {"negative_controls": {"required_categories": ["output_gate"]}}
    assert CT.category_problems(fam2, {}, {"my_gate": {"verdict": "ok"}}, specs2, {}) == []
    assert CT.category_problems(fam2, {}, {"my_gate": {"verdict": "ok", "below_tol": "x"}}, specs2, {})
    # family controls (negative_controls.controls[].id) count for their category
    fam3 = {"negative_controls": {"required_categories": ["state:prev_comb"],
                                  "controls": [{"id": "zero_prev_comb", "category": "state:prev_comb"}]}}
    assert CT.category_problems(fam3, {}, {"zero_prev_comb": {"verdict": "ok"}}, {}, {}) == []
    assert CT.category_problems(fam3, {}, {}, {}, {})
    # an unknown category is refused
    assert CT.category_problems({"negative_controls": {"required_categories": ["bogus"]}}, {}, {}, {}, {})


def _rep_from_meta(meta, tol_jitter=1.0):
    rep = Rep()
    rep.info["task_controls"] = {
        n: {"verdict": "ok", "min_failing_err": v["min_failing_err"] * tol_jitter, "checks": v["checks"],
            "bug": v["bug"], "case_errors_exact": {"eager": {"w1": v["min_failing_err"]}},
            "nonfinite_cases": v.get("nonfinite_cases") or {}}
        for n, v in meta["numerics"]["negative_controls"].items()}
    return rep


def test_verify_never_writes_meta(tmp_path):
    meta = _fix("vllm_dense", "meta.json")
    task = tmp_path / "task"
    task.mkdir()
    (task / "meta.json").write_text(json.dumps({"tol": meta["tol"], "numerics": {"keep": 1}}))
    before = (task / "meta.json").read_bytes()
    rep = _rep_from_meta(meta)
    rep.info["task_controls"]["small"] = {"verdict": "ok", "below_tol": "why", "max_rel_err": 0.001, "bug": "b"}
    rec = CT.record_task_controls(str(task), rep, into="verdict")
    assert (task / "meta.json").read_bytes() == before
    assert sorted(rec["negative_controls"]) == sorted(meta["numerics"]["negative_controls"])
    assert rec["below_tol_controls"] == {"small": {"max_rel_err": 0.001, "bug": "b", "why": "why"}}
    got = CT.record_task_controls(str(task), rep, into="meta")      # the OLD --record path
    m = json.loads((task / "meta.json").read_text())
    assert m["numerics"]["negative_controls"] == got == rec["negative_controls"]
    assert m["numerics"]["keep"] == 1 and "small" in m["numerics"]["below_tol_controls"]
    with pytest.raises(ValueError):
        CT.record_task_controls(str(task), rep, into="both")


def test_verify_caught_set_equals_meta_record(tmp_path):
    meta = _fix("vllm_dense", "meta.json")
    tol = meta["tol"]
    meta_rec = meta["numerics"]["negative_controls"]
    verdict = CT.record_task_controls(str(tmp_path), _rep_from_meta(meta, 1.03), into="verdict")
    assert CT.same_caught_set(meta_rec, verdict, tol) == []
    assert CT.same_caught_set({"negative_controls": meta_rec}, verdict, tol) == []       # meta.numerics form
    v2 = json.loads(json.dumps(verdict))
    del v2["negative_controls"]["skip_all_reduce"]
    v2["negative_controls"]["scale_input_layernorm"]["checks"] = ["eager"]
    v2["negative_controls"]["negate_self_attn_q_norm"]["min_failing_err"] = tol / 2
    probs = CT.same_caught_set(meta_rec, v2, tol)
    assert any("skip_all_reduce: caught in the meta record, not caught by verify" in p for p in probs)
    assert any("scale_input_layernorm: failing checks differ" in p for p in probs)
    assert any("negate_self_attn_q_norm: min_failing_err" in p for p in probs)
    # non-finite: only with nonfinite_cases in one of its checks
    v3 = json.loads(json.dumps(verdict))
    v3["negative_controls"]["skip_all_reduce"].update(min_failing_err=None, nonfinite_cases={"sequence": ["kv_write"]})
    assert CT.same_caught_set(meta_rec, v3, tol) == []
    v3["negative_controls"]["skip_all_reduce"]["nonfinite_cases"] = {}
    assert CT.same_caught_set(meta_rec, v3, tol)


def test_witness_order_runs_all_checks():
    PC = _plan_tool()                # witness_order: tools/plan_controls.py since MKSLIM3-T6-1 (no judge caller)
    cases = [{"sig": "w4_ctx8192"}, {"sig": "w1_ctx8192"}, {"sig": "w1_ctx1024"}, {"sig": "w4_ctx1024"}]
    order = PC.witness_order(cases, {"checks": ["eager", "random"]})
    assert order[0] == "w1_ctx1024" and sorted(order) == sorted(c["sig"] for c in cases)
    assert PC.witness_order(["b", "a"], None) == ["b", "a"]
    assert PC.witness_order([], {}) == []
    # order only: the verdict over the reordered cases equals the verdict over the original ones
    spec = {"checks": ["eager", "random"]}
    sec = [case(c["sig"], c["sig"] != "w1_ctx1024", 0.0 if c["sig"] != "w1_ctx1024" else 0.4) for c in cases]
    by = {c["case"]: c for c in sec}
    a = CT.eval_task_control("c", spec, False, None, report(eager=sec, random=sec))
    b = CT.eval_task_control("c", spec, False, None, report(eager=[by[s] for s in order], random=[by[s] for s in order]))
    assert a[0] == b[0] is True and a[1]["checks"] == b[1]["checks"]
    only_eager = CT.eval_task_control("c", spec, False, None, report(eager=[by[s] for s in order]))
    assert not only_eager[0]       # every declared check still has to show it


# ---------------------------------------------------------------------------------------------------------------
# controls_rt template
# ---------------------------------------------------------------------------------------------------------------

def test_rendered_template_compiles_decoder_carried_multipool():
    for name in list(CT.CONTROLS) + ["skip_kv_write@model.layers.2.self_attn.indexer.k_cache"]:
        dec = RT.render(name, "/t/kernel_src/mk_adapter.py", "MkLayer", 0.02, decoder=True)
        assert "DECODER, OWN = " + repr(name) + ", 0.02, True, None" in dec
        own = RT.render(name, "/t/kernel_src/mk_adapter.py", "MkLayer", 0.02, own=[0, 2])
        assert ", 0.02, True, [0, 2]" in own
        plain = RT.render(name, "/t/kernel_src/mk_adapter.py", "MkLayer", 0.02)
        assert ", 0.02, False, None" in plain
        assert "WITHIN_DIV, SCALE_K = 10.0, 4.0" in plain
    assert 1.0 / CONST["WITHIN_TOL_FACTOR_OF_TOL"] == 10.0     # TOL / 10.0 exactly as OLD
    assert CT.render_control("noop", "/x.py", "MkL", 0.01) == RT.render("noop", "/x.py", "MkL", 0.01)
    for bad in ("scale_input_layernorm", "scale_out@pool", "skip_kv_write@"):
        with pytest.raises(ValueError):
            RT.render(bad, "/x.py", "MkL", 0.01)


LAYER_SRC = '''
import torch


class MkLayer(torch.nn.Module):
    """A fake decoder layer: writes rows ``slots`` of two pools and a counter row outside them."""

    def __init__(self):
        super().__init__()
        self.kv = torch.zeros(8, 3)
        self.kv2 = torch.zeros(4, 8, 3)
        self.calls = 0

    def forward(self, x, slots):
        self.calls += 1
        self.kv.index_copy_(0, slots, x)
        self.kv2.index_copy_(1, slots, x.unsqueeze(0).expand(4, -1, -1).contiguous())
        self.kv[7] += 1.0           # not a KV row this forward reports: must stay written
        return x * 2.0 + self.calls, x + 1.0
'''

HOOKS_SRC = '''
def kv_rows(layer, args, kwargs):
    slots = args[1]
    return {"main": (layer.kv, 0, slots), "idx": (layer.kv2, 1, slots)}
'''

HOOKS_SPLIT_SRC = HOOKS_SRC + '''

def split_out(out, args, kwargs):
    return out["branch"], out.get("residual")


def join_out(out, args, kwargs, branch, residual):
    return {"branch": branch, "residual": residual}
'''

LAYER_DICT_SRC = LAYER_SRC.replace("return x * 2.0 + self.calls, x + 1.0",
                                   'return {"branch": x * 2.0 + self.calls, "residual": x + 1.0}')


def _rt_task(tmp_path, monkeypatch, hooks=HOOKS_SRC, layer=LAYER_SRC):
    torch = pytest.importorskip("torch")
    (tmp_path / "kernel_src").mkdir(exist_ok=True)
    (tmp_path / "kernel_src" / "mk_adapter.py").write_text(layer)
    (tmp_path / "layer_hooks.py").write_text(hooks)
    monkeypatch.setenv("MK_TASK_DIR", str(tmp_path))
    for k in [k for k in sys.modules if k in ("_mk_ctl_layer_hooks", "_mk_verify_orig")]:
        monkeypatch.delitem(sys.modules, k)
    return torch


def _control(tmp_path, name, tol=0.02, orig=None, **kw):
    src = RT.render(name, str(orig or tmp_path / "kernel_src" / "mk_adapter.py"), "MkLayer", tol, **kw)
    p = tmp_path / f"ctl_{name.replace('@', '_at_')}_{len(kw)}_{abs(hash(str(orig)))}.py"
    p.write_text(src)
    return _load(f"_t_ctl_{abs(hash(str(p)))}", str(p)).MkLayer


def test_skip_kv_write_restores_exactly_written_rows(tmp_path, monkeypatch):
    torch = _rt_task(tmp_path, monkeypatch)
    x, slots = torch.arange(6.0).reshape(2, 3) + 1.0, torch.tensor([2, 5])
    lay = _control(tmp_path, "skip_kv_write")()
    kv0, kv20 = lay.kv.clone(), lay.kv2.clone()
    out = lay(x, slots)
    assert torch.equal(out[0], x * 2.0 + 1) and lay.calls == 1      # the forward ran as native
    assert torch.equal(lay.kv[:7], kv0[:7]) and torch.equal(lay.kv2, kv20)          # the written rows restored
    assert lay.kv[7].tolist() == [1.0, 1.0, 1.0]       # a row outside kv_rows stays as the forward left it
    # @pool: only that pool's rows
    one = _control(tmp_path, "skip_kv_write@idx")()
    one(x, slots)
    assert torch.equal(one.kv2, torch.zeros(4, 8, 3)) and torch.equal(one.kv[slots], x)
    with pytest.raises(RuntimeError, match="no KV pool 'nope'"):
        _control(tmp_path, "skip_kv_write@nope")()(x, slots)
    # fp8 storage: restored through a byte view
    if hasattr(torch, "float8_e4m3fn"):
        (tmp_path / "fp8_layer.py").write_text(FP8_LAYER_SRC)
        f8 = _control(tmp_path, "skip_kv_write@main", orig=tmp_path / "fp8_layer.py")()
        before = f8.kv.view(torch.uint8).clone()
        f8(x, slots)
        assert torch.equal(f8.kv.view(torch.uint8), before) and f8.calls == 1


FP8_LAYER_SRC = '''
import torch


class MkLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.kv = torch.zeros(8, 3, dtype=torch.float8_e4m3fn)
        self.kv.view(torch.uint8)[2] = 7
        self.kv2 = torch.zeros(4, 8, 3)
        self.calls = 0

    def forward(self, x, slots):
        self.calls += 1
        self.kv.view(torch.uint8)[slots] = 99
        return x, x
'''


def test_output_controls_factors(tmp_path, monkeypatch):
    torch = _rt_task(tmp_path, monkeypatch)
    tol = 0.02
    x, slots = torch.arange(6.0).reshape(2, 3) + 1.0, torch.tensor([0, 1])
    native = _load("_t_native_layer2", str(tmp_path / "kernel_src" / "mk_adapter.py")).MkLayer
    want = native()(x, slots)
    got = _control(tmp_path, "scale_out", tol)()(x, slots)
    assert all(torch.allclose(g, w * (1.0 + 4.0 * tol), rtol=0, atol=0) for g, w in zip(got, want))
    got = _control(tmp_path, "noop", tol)()(x, slots)
    assert all(torch.equal(g, w) for g, w in zip(got, want))
    got = _control(tmp_path, "within_tol", tol, decoder=True)()(x, slots)
    assert torch.equal(got[0], want[0] * (1.0 + tol / 10.0)) and torch.equal(got[1], want[1])
    got = _control(tmp_path, "within_tol", tol, own=[1])()(x, slots)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1] * (1.0 + tol / 10.0))
    got = _control(tmp_path, "within_tol", tol)()(x, slots)
    assert all(torch.equal(g, w * (1.0 + tol / 10.0)) for g, w in zip(got, want))
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    skew = _control(tmp_path, "rank_skew", tol)
    assert all(torch.equal(g, w) for g, w in zip(skew()(x, slots), want))
    monkeypatch.setenv("RANK", "1")
    assert all(torch.equal(g, w * (1.0 + 4.0 * tol)) for g, w in zip(skew()(x, slots), want))
    stale = _control(tmp_path, "stale_output", tol)()
    first = stale(x, slots)
    second = stale(x, slots)            # the native output differs (calls counter); stale returns the first
    assert torch.equal(second[0], first[0]) and stale.calls == 2
    third = stale(torch.ones(1, 3), torch.tensor([3]))      # another input shape: genuine
    assert torch.equal(third[0], torch.ones(1, 3) * 2.0 + 3)


def test_split_join_hook_path(tmp_path, monkeypatch):
    torch = _rt_task(tmp_path, monkeypatch, hooks=HOOKS_SPLIT_SRC, layer=LAYER_DICT_SRC)
    tol = 0.05
    x, slots = torch.ones(2, 3), torch.tensor([0, 1])
    got = _control(tmp_path, "scale_out", tol)()(x, slots)
    assert torch.equal(got["branch"], (x * 2.0 + 1) * (1.0 + 4.0 * tol))
    assert torch.equal(got["residual"], (x + 1.0) * (1.0 + 4.0 * tol))
    got = _control(tmp_path, "within_tol", tol, decoder=True)()(x, slots)
    assert torch.equal(got["branch"], (x * 2.0 + 1) * (1.0 + tol / 10.0)) and torch.equal(got["residual"], x + 1.0)
    got = _control(tmp_path, "within_tol", tol)()(x, slots)
    assert torch.equal(got["residual"], (x + 1.0) * (1.0 + tol / 10.0))
    stale = _control(tmp_path, "stale_output", tol)()
    a, b = stale(x, slots), stale(x, slots)
    assert torch.equal(a["branch"], b["branch"])


# ---------------------------------------------------------------------------------------------------------------
# default_controls, S15, overlay, tv, unrun
# ---------------------------------------------------------------------------------------------------------------

def _mk_task(tmp_path, specs, adapters=None, kv=None):
    task = tmp_path / "task"
    (task / "controls").mkdir(parents=True, exist_ok=True)
    (task / "controls" / "controls.json").write_text(json.dumps(specs))
    for n in specs:
        (task / "controls" / n).mkdir(exist_ok=True)
        (task / "controls" / n / "mk_adapter.py").write_text((adapters or {}).get(n, "X = 1\n"))
    if kv is not None:
        (task / "facts").mkdir(exist_ok=True)
        (task / "facts" / "kv.json").write_text(json.dumps(kv))
    return str(task)


def test_default_controls_per_pool(tmp_path):
    two = {"caches": [{"key": "model.layers.3.self_attn.attn", "path": "self_attn.attn"},
                      {"key": "model.layers.3.self_attn.indexer.k_cache", "path": "self_attn.indexer.k_cache"},
                      {"key": "gone", "path": "x", "status": "no_cache"}]}
    task = _mk_task(tmp_path, {}, kv=two)
    assert CT.default_controls(task, {}) == list(CT.CONTROLS) + [
        "skip_kv_write@model.layers.3.self_attn.attn", "skip_kv_write@model.layers.3.self_attn.indexer.k_cache"]
    shutil.rmtree(task)
    task = _mk_task(tmp_path, {}, kv=_fix("vllm_dense", "kv.json"))
    assert CT.default_controls(task, {"control_set": 2}) == list(CT.CONTROLS)
    shutil.rmtree(task)
    task = _mk_task(tmp_path, {}, kv=_fix("sgl_dsv4", "kv.json"))
    extra = CT.default_controls(task, {})[len(CT.CONTROLS):]
    assert len(extra) == 5 and all(n.startswith("skip_kv_write@model.layers.2.") for n in extra)


@pytest.mark.parametrize("row", ["vllm_dense", "sgl_moe", "sgl_dsv4"])
def test_check_task_controls_old_fixtures(tmp_path, row):
    specs = _fix(row, "controls.json")
    meta = _fix(row, "meta.json")
    task = _mk_task(tmp_path, specs)
    rep = Rep()
    CT.check_task_controls(task, meta, rep, True)
    assert rep.errors == []
    if row == "sgl_dsv4":
        assert "wrong_v_scale" in rep.info["controls_not_generated"]
    rep = Rep()
    CT.check_task_controls(task, meta, rep, False)       # graph_replay is not a check without graphs
    assert any("unknown checks ['graph_replay']" in e for e in rep.errors)
    specs = dict(specs)
    name = sorted(specs)[0]
    specs[name] = dict(specs[name], category="bogus")
    specs["ghost"] = {"checks": ["eager"]}
    (tmp_path / "task" / "controls" / "controls.json").write_text(json.dumps(specs))
    rep = Rep()
    CT.check_task_controls(task, dict(meta, controls_not_generated={"x": {"kind": "k"}}), rep, True)
    assert any(f"task control {name}: category 'bogus'" in e for e in rep.errors)
    assert any("ghost: listed in controls.json but controls/ghost/ is missing" in e for e in rep.errors)
    assert any("controls_not_generated must map" in e for e in rep.errors)
    for good in ("tp_allreduce", "state:prev_comb", "param:mlp.gate.weight", "kv_write@model.layers.2.x"):
        assert CT.category_ok(good)
    for bad in ("state:", "kv_write@", "", None, "tv2"):
        assert not CT.category_ok(bad)


def test_build_control_overlay(tmp_path):
    task = tmp_path / "task"
    (task / "mk_ut").mkdir(parents=True)
    (task / "kernel_src").mkdir()
    (task / "kernel_src" / "mk_adapter.py").write_text("class MkL:\n    pass\n")
    log = tmp_path / "argv.json"
    (task / "mk_ut" / "overlay_setup.py").write_text(
        "import json, sys\nopen(%r, 'w').write(json.dumps(sys.argv[1:]))\n" % str(log))
    meta = dict(_fix("sgl_dsv4", "meta.json"))
    meta["candidate_bind"] = dict(meta["candidate_bind"], impl_attr="MkL")
    ov = CT.build_control_overlay(str(task), meta, "skip_kv_write@model.layers.2.self_attn.indexer.k_cache", 0.02)
    assert ov == str(task / "_verify_overlay_skip_kv_write@model.layers.2.self_attn.indexer.k_cache")
    argv = json.loads(log.read_text())
    assert argv[0] == "add-rebind" and argv[argv.index("--impl-attr") + 1] == "MkL"
    impl = argv[argv.index("--impl-file") + 1]
    src = open(impl).read()
    assert ", 0.02, True, []" in src        # DSv4 form carried: own outputs [] (the increment output is not scaled)
    meta["candidate_bind"] = dict(meta["candidate_bind"], kind="wrap")
    with pytest.raises(RuntimeError, match="rebind only"):
        CT.build_control_overlay(str(task), meta, "noop", 0.02)
    with pytest.raises(RuntimeError, match="missing"):
        CT.rebind_overlay(str(task), meta, "x", str(task / "nope.py"))


def test_tv_controls_judged_exact_checks():
    PC = _plan_tool()                # tv_run_spec: tools/plan_controls.py since MKSLIM3-T6-1 (no judge caller)
    spec, anyc = PC.tv_run_spec("tv_decode_metadata", {"below_tol": "x", "bug": "b"}, any_check=True)
    assert spec == {"checks": ["eager", "random", "sequence"], "bug": "b"} and anyc is False
    spec, anyc = PC.tv_run_spec("tv_skip_last_kv_slot", {"checks": ["sequence"], "category": "tv"}, True)
    assert spec["category"] == "tv" and anyc is False
    s = {"checks": ["eager"]}
    assert PC.tv_run_spec("other", s, True) == (s, True)
    rep = report(sequence=[case("seq", False, 0.3)])
    assert not CT.eval_task_control("tv_decode_metadata", *PC.tv_run_spec("tv_decode_metadata", {}, True)[:1],
                                    False, None, rep, False)[0]


def test_unrun_controls():
    rep = Rep()
    rep.info = {"controls": {"noop": {"verdict": "ok"}, "scale_out": {"verdict": "FAIL", "why": "control could not "
                                                                                            "run: OOM"}},
                "task_controls": {"a": {"verdict": "FAIL", "why": "NO_EFFECT"},
                                  "b": {"verdict": "FAIL", "why": "control could not run: x"}}}
    assert CT._unrun_controls(rep) == ["control scale_out", "task control b"]


# ---------------------------------------------------------------------------------------------------------------
# tools/plan_controls.py (method): regenerates the OLD generated controls byte for byte
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("row,fw,names", [
    ("vllm_dense", "vllm", ("scale_input_layernorm", "skip_all_reduce")),
    ("sgl_moe", "sglang", ("scale_input_layernorm", "skip_all_reduce", "wrong_experts")),
])
def test_plan_controls_tool_matches_old(tmp_path, row, fw, names):
    P = _plan_tool()
    meta = _fix(row, "meta.json")
    task = tmp_path / "task"
    task.mkdir()
    (task / "meta.json").write_text(json.dumps(meta))
    loaded = _fix(row, "layer_weights_rank0.json")
    written, kept, notes = P.generate(str(task), framework=fw, target=meta["candidate_bind"]["target"],
                                      tp=meta["tp"], graph=True, kv_cache_dtype=meta["regime"]["kv_cache_dtype"],
                                      loaded=loaded, meta=meta)
    old_specs = _fix(row, "controls.json")
    specs = json.loads((task / "controls" / "controls.json").read_text())
    for n in names:
        assert n in written
        with open(os.path.join(FIX, row, "adapters", f"{n}.py.txt")) as fh:
            assert (task / "controls" / n / "mk_adapter.py").read_text() == fh.read(), n
        assert {k: v for k, v in specs[n].items() if k != "category"} == old_specs[n]
        assert CT.category_ok(specs[n]["category"])
    assert specs["skip_all_reduce"]["category"] == "tp_allreduce"
    assert specs["scale_input_layernorm"]["category"] == "norm"
    # a hand-written control is kept
    (task / "controls" / "skip_all_reduce" / "mk_adapter.py").write_text("# hand\n")
    written, kept, _ = P.generate(str(task), framework=fw, target=meta["candidate_bind"]["target"], tp=meta["tp"],
                                  graph=True, kv_cache_dtype="auto", loaded=loaded, meta=meta)
    assert "skip_all_reduce" in kept and (task / "controls" / "skip_all_reduce" / "mk_adapter.py").read_text() == "# hand\n"
    # what it wrote passes the judge's static S15
    rep = Rep()
    CT.check_task_controls(str(task), meta, rep, True)
    assert rep.errors == []


def test_plan_tool_topk_and_prev_topk(tmp_path):
    P = _plan_tool()
    task = tmp_path / "t"
    task.mkdir()
    w, k = P.write_topk_controls(str(task), "pkg.mod:Layer", "mk_adapter", True)
    assert sorted(w) == sorted(P.TOPK_CONTROLS)
    w, k = P.write_prev_topk_control(str(task), "pkg.mod:Layer", "mk_adapter", {"call_names": ["prev_topk_indices"]},
                                     False, [], [])
    assert w == ["corrupt_prev_topk"]
    specs = P.add_categories(str(task), list(P.TOPK_CONTROLS) + ["corrupt_prev_topk"])
    assert specs["corrupt_topk_out"]["category"] == "topk_out" and specs["corrupt_prev_topk"]["category"] == "prev_topk"
    for n in specs:
        compile((task / "controls" / n / "mk_adapter.py").read_text(), n, "exec")
