"""contract_finish CPU tests: judge_specs §5 / test_plan §3 (+ N-6, N-7, G-7, S-11, S-12, S-SMOKE, C-1, O-5)."""
import ast
import inspect
import json
import os

import contract_fake as CFK
import contract_finish as CF
import ref_lib as RL
import tol_rule as TR

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "contract", "T11")
FLIP = ("{what} rounds to {fmt} a value off by delta={d} (not repeated by the reference): p<=min(1, delta/u)={p} of "
        "the elements move one step <=2u={u2}; the next sum: sqrt(p)*2u={v} (replaces delta)")


def _run(tmp_path, **kw):
    task = CFK.make_task(str(tmp_path), **{k: v for k, v in kw.items() if k in ("judge_options",)})
    c = CFK.make_contract(str(tmp_path), **{k: v for k, v in kw.items() if k not in ("judge_options",)})
    chk = RL.check_refs(task, c)
    cal = TR.calibrate(task, c, chk, gpu_ids="0", work=str(tmp_path / "w"), kut="/nonexistent")
    return task, c, chk, cal, CF.finish(task, c, chk, cal)


def test_finish_ok_and_meta_patch(tmp_path):
    task, c, chk, cal, body = _run(tmp_path)
    assert body["ok"], body["problems"]
    lt = round(cal["layer_tol"], 6)
    assert body["layer_tol"] == lt and body["meta_patch"]["tol"] == lt
    assert body["meta_patch"]["numerics.layer_tol"] == lt
    assert body["meta_patch"]["numerics.layer_tol_derivation"]["measured"] == cal["derivation"]["measured"]
    assert body["records"]["derived_mech"] == 0.01 and body["probe_points"]


def test_finish_has_no_smoke_items():
    src = inspect.getsource(CF.finish)
    assert "smoke" not in src and "stage_root" not in src
    assert not any(i in CF.FINISH_ITEMS for i in ("F4", "F8", "F11", "F12", "F13", "F14", "F17", "F19", "F23", "F25"))
    names = {n.name for n in ast.parse(open(CF.__file__).read()).body if isinstance(n, ast.FunctionDef)}
    assert not names & {"smoke_problems", "inflight_problems", "kv_write_skip_problems"}


def test_f9_meta_patch_rounding():
    p = CF.meta_patch({"layer_tol": 0.0123456789, "derivation": {"derived": 1}})
    assert p["tol"] == 0.012346 and p["numerics.layer_tol"] == 0.012346 and "compare.out_scale" not in p


def test_meta_patch_out_scale_when_per_output():
    p = CF.meta_patch({"layer_tol": 0.01, "derivation": {}, "per_output": {"applied": True,
                                                                           "out_scale": {"branch": 1.0, "residual": 2.5}}})
    assert p["compare.out_scale"] == {"branch": 1.0, "residual": 2.5}


def test_apply_meta_patch_nested():
    m = {"tol": 0.02, "numerics": {"baseline_noise": {"max_rel_err": 0}}, "compare": {"form": "x"}}
    out = CF.apply_meta_patch(m, {"tol": 0.01, "numerics.layer_tol": 0.01, "compare.out_scale": {"residual": 2.0}})
    assert out["tol"] == 0.01 and out["numerics"]["layer_tol"] == 0.01 and out["numerics"]["baseline_noise"]
    assert out["compare"] == {"form": "x", "out_scale": {"residual": 2.0}} and m["tol"] == 0.02


def test_refusals_schema(tmp_path):
    c = CFK.make_contract(str(tmp_path))
    assert CF.load_refusals(c) == ([], [])
    with open(os.path.join(c, "refusals.json"), "w") as fh:
        json.dump({"schema": "mk_refusals/1", "refusals": [{"what": "ep", "reason": "", "fallback": "x"}]}, fh)
    _, p = CF.load_refusals(c)
    assert len(p) == 2
    os.remove(os.path.join(c, "refusals.json"))
    assert CF.load_refusals(c)[1]


def test_template_keep_kv_write():
    p = CF.kv_write_keep_problems([{"id": "attn", "kv": True}, {"id": "w", "kv": True, "kv_write_skip": "written by qk"},
                                   {"id": "k", "kv": True, "kv_write": {"layout": {}}}])
    assert len(p) == 1 and p[0].startswith("stage attn")


def test_derived_checked_option_stricter_only(tmp_path):
    """N-7 default on: layer_derived above the mechanical composition of the stage tols is a problem."""
    _, _, _, _, body = _run(tmp_path, layer_derived=0.05, stage_tol=0.01)
    assert not body["ok"] and any(p.startswith("N-7:") for p in body["problems"])
    assert body["records"]["derived_over_mech"] == 5.0 and body["records"]["options"]["derived_checked"]


def test_port_tol_over_bound_record_only(tmp_path):
    _, _, _, _, body = _run(tmp_path, stage_tol=0.01)
    outs = [p for p in body["records"]["ports"] if p["dir"] == "out"]
    assert outs and outs[0]["tol_over_bound"] is True and body["ok"]


def test_flip_beyond_one_step_refused():
    ok = FLIP.format(what="a", fmt="bf16", d="0.00402", p="1", u2="0.00781", v="0.00781")
    bad = FLIP.format(what="b", fmt="fp8_e4m3fnuz", d="0.168", p="1", u2="0.125", v="0.125")
    doc = {"numerics": {"layer_derivation": [ok]}, "stages": [{"id": "s", "numerics": {"derivation": [bad]}}]}
    p = CF.flip_bound_problems(doc)
    assert len(p) == 1 and p[0].startswith("N-6: stage s.numerics.derivation[0]")


def test_finish_n6_problem(tmp_path):
    bad = FLIP.format(what="q", fmt="fp8_e4m3fnuz", d="0.3", p="1", u2="0.125", v="0.125")
    _, _, _, _, body = _run(tmp_path, derivation=[bad])
    assert not body["ok"] and any(p.startswith("N-6:") for p in body["problems"])


def test_gate_report_records(tmp_path):
    _, _, _, _, body = _run(tmp_path)
    g = body["records"]["gate_report"]
    assert g["available"] and {"tol_over_frozen", "derived_mech", "margin_depth", "seq_only_controls", "tie_tokens",
                               "state_write_unchecked_stages"} <= set(g)


def test_weak_controls_only_flag():
    cal = {"weak_controls": {"a": {}}}
    assert CF.weak_controls_only(["calibrate: control a: no check catches it at 3 x ..."], cal)
    assert not CF.weak_controls_only(["calibrate: control a: x", "N-7: ..."], cal)


def test_regress_T11_contract():
    """S2 fixture (OLD t6b tier-0 T11): same layer_tol to 6 places through the new rule + patch; the OLD derivation
    is refused by N-6 (two fp8 flip terms with delta 0.168 / 0.174 > 2u = 0.125 and a bf16 one): a recorded finding,
    the architect re-derives (carry delta) -- N-7 holds (layer_derived 0.414 < derived_mech 0.499)."""
    cal = json.load(open(os.path.join(FIX, "calibration.json")))
    meta = json.load(open(os.path.join(FIX, "task_meta_pre_contract.json")))
    sj = json.load(open(os.path.join(FIX, "stages.json")))
    d = cal["derivation"]
    c = TR.calibration(d["derived"], d["measured"], d["noise"], meta["tol"])
    assert CF.meta_patch(c)["tol"] == round(cal["layer_tol"], 6) == 0.394707
    mech, chain = CF.derived_mech(sj)
    assert sj["numerics"]["layer_derived"] < mech and len(chain) == 12
    assert len(CF.flip_bound_problems(sj)) == 4
    rep = CF.gate_report_of(dict(cal), sj, json.load(open(os.path.join(FIX, "ref_check.json"))), (0.02, "freeze"))
    assert rep["available"] and rep["margin_depth"] == 2 and "weak_l1_gate" in rep["labels"]
